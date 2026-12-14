//! Starts, watches and stops the Python engine (the existing FastAPI backend).
//!
//! The engine listens on 127.0.0.1 only, on a free port picked here, and
//! rejects requests without the random session key made at each launch.
//! The engine's stdin stays open for as long as this app runs; if the app
//! dies, the engine sees EOF and shuts down instead of holding the camera.

use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager};

/// Exit code the engine uses when model files fail the signature/hash check.
const EXIT_INTEGRITY: i32 = 3;
const MAX_QUICK_FAILURES: u32 = 3;
const STARTUP_TIMEOUT: Duration = Duration::from_secs(240);

#[derive(Clone, Serialize)]
pub struct EngineInfo {
    /// "starting" | "ready" | "restarting" | "failed" | "stopped"
    pub state: String,
    pub url: String,
    pub key: String,
    pub message: Option<String>,
    pub data_dir: String,
}

pub struct Engine {
    pub key: String,
    pub data_dir: PathBuf,
    port: Mutex<u16>,
    state: Mutex<(String, Option<String>)>,
    child: Mutex<Option<Child>>,
    stdin: Mutex<Option<ChildStdin>>,
    last_error: Mutex<Option<String>>,
    quitting: AtomicBool,
}

impl Engine {
    pub fn new(data_dir: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            key: random_key(),
            data_dir,
            port: Mutex::new(0),
            state: Mutex::new(("starting".into(), None)),
            child: Mutex::new(None),
            stdin: Mutex::new(None),
            last_error: Mutex::new(None),
            quitting: AtomicBool::new(false),
        })
    }

    pub fn port(&self) -> u16 {
        *self.port.lock().unwrap()
    }

    pub fn info(&self) -> EngineInfo {
        let (state, message) = self.state.lock().unwrap().clone();
        EngineInfo {
            state,
            url: format!("http://127.0.0.1:{}", self.port()),
            key: self.key.clone(),
            message,
            data_dir: self.data_dir.to_string_lossy().into_owned(),
        }
    }

    pub fn is_ready(&self) -> bool {
        self.state.lock().unwrap().0 == "ready"
    }

    fn set_state(&self, app: &AppHandle, state: &str, message: Option<String>) {
        *self.state.lock().unwrap() = (state.to_string(), message);
        let _ = app.emit("engine-status", self.info());
    }

    /// Start the supervisor thread: spawn, wait for health, restart on crash.
    pub fn start(self: &Arc<Self>, app: AppHandle) {
        let engine = Arc::clone(self);
        thread::spawn(move || engine.supervise(app));
    }

    fn supervise(self: Arc<Self>, app: AppHandle) {
        let mut quick_failures = 0u32;
        loop {
            if self.quitting.load(Ordering::SeqCst) {
                return;
            }
            let started = Instant::now();
            if let Err(e) = self.spawn(&app) {
                self.set_state(&app, "failed", Some(format!("Could not start the engine: {e}")));
                return;
            }
            self.wait_until_ready(&app);
            let code = self.wait_for_exit();
            if self.quitting.load(Ordering::SeqCst) {
                self.set_state(&app, "stopped", None);
                return;
            }
            let detail = self.last_error.lock().unwrap().clone();
            if code == Some(EXIT_INTEGRITY) {
                self.set_state(&app, "failed", detail.or(Some("Model files failed the integrity check.".into())));
                return;
            }
            if started.elapsed() < Duration::from_secs(60) {
                quick_failures += 1;
            } else {
                quick_failures = 1;
            }
            if quick_failures >= MAX_QUICK_FAILURES {
                let msg = detail.unwrap_or_else(|| "The engine keeps stopping. Check the logs folder.".into());
                self.set_state(&app, "failed", Some(msg));
                return;
            }
            self.set_state(&app, "restarting", Some("The engine stopped unexpectedly and is restarting.".into()));
            thread::sleep(Duration::from_secs(3));
        }
    }

    fn engine_command(&self, app: &AppHandle) -> Result<(Command, PathBuf), String> {
        // Development: run the engine from source with a Python of your choice.
        //   SAFESPACE_ENGINE_PY=/path/to/venv/bin/python npm run dev
        if cfg!(debug_assertions) {
            if let Ok(py) = std::env::var("SAFESPACE_ENGINE_PY") {
                let desktop = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
                let script = desktop.join("engine").join("safespace_engine.py");
                let models = std::env::var("SAFESPACE_MODELS_DIR")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| desktop.join("models"));
                let mut cmd = Command::new(py);
                cmd.arg(script);
                return Ok((cmd, models));
            }
        }
        let res = app.path().resource_dir().map_err(|e| e.to_string())?;
        let exe = if cfg!(windows) { "safespace-engine.exe" } else { "safespace-engine" };
        let path = res.join("engine").join(exe);
        if !path.is_file() {
            return Err(format!(
                "{} is missing. Build the engine first, or set SAFESPACE_ENGINE_PY in development.",
                path.display()
            ));
        }
        Ok((Command::new(path), res.join("models")))
    }

    fn spawn(&self, app: &AppHandle) -> Result<(), String> {
        *self.last_error.lock().unwrap() = None;
        let port = free_port().map_err(|e| e.to_string())?;
        *self.port.lock().unwrap() = port;
        std::fs::create_dir_all(self.data_dir.join("logs")).map_err(|e| e.to_string())?;

        let (mut cmd, models_dir) = self.engine_command(app)?;
        cmd.env("SAFESPACE_DATA_DIR", &self.data_dir)
            .env("SAFESPACE_MODELS_DIR", &models_dir)
            .env("SAFESPACE_PORT", port.to_string())
            .env("SAFESPACE_API_KEY", &self.key)
            .env("SAFESPACE_PROFILE", "desktop")
            .env("PYTHONUNBUFFERED", "1")
            .current_dir(&self.data_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd.spawn().map_err(|e| e.to_string())?;
        let log_path = self.data_dir.join("logs").join("engine-console.log");
        if let Some(out) = child.stdout.take() {
            pipe_to_log(out, log_path.clone(), None);
        }
        if let Some(err) = child.stderr.take() {
            pipe_to_log(err, log_path, Some(app.state::<Arc<Engine>>().inner().clone()));
        }
        *self.stdin.lock().unwrap() = child.stdin.take();
        *self.child.lock().unwrap() = Some(child);
        self.set_state(app, "starting", Some("Loading models and cameras...".into()));
        Ok(())
    }

    fn wait_until_ready(&self, app: &AppHandle) {
        let deadline = Instant::now() + STARTUP_TIMEOUT;
        while Instant::now() < deadline {
            if self.quitting.load(Ordering::SeqCst) || self.exited() {
                return;
            }
            if let Some((200, _)) = http(self.port(), "GET", "/", None) {
                self.set_state(app, "ready", None);
                return;
            }
            thread::sleep(Duration::from_millis(500));
        }
        *self.last_error.lock().unwrap() = Some("The engine did not answer within 4 minutes.".into());
        self.kill();
    }

    fn exited(&self) -> bool {
        match self.child.lock().unwrap().as_mut() {
            Some(c) => !matches!(c.try_wait(), Ok(None)),
            None => true,
        }
    }

    fn wait_for_exit(&self) -> Option<i32> {
        loop {
            {
                let mut guard = self.child.lock().unwrap();
                match guard.as_mut() {
                    None => return None,
                    Some(c) => match c.try_wait() {
                        Ok(Some(status)) => {
                            *guard = None;
                            return status.code();
                        }
                        Ok(None) => {}
                        Err(_) => return None,
                    },
                }
            }
            thread::sleep(Duration::from_millis(500));
        }
    }

    fn kill(&self) {
        if let Some(c) = self.child.lock().unwrap().as_mut() {
            let _ = c.kill();
        }
    }

    /// Ask the engine to finish clips and close cameras, then make sure it is gone.
    pub fn stop(&self) {
        self.quitting.store(true, Ordering::SeqCst);
        let _ = http(self.port(), "POST", "/desktop/shutdown", Some(&self.key));
        // Closing stdin is the engine's second signal to exit.
        *self.stdin.lock().unwrap() = None;
        let deadline = Instant::now() + Duration::from_secs(8);
        while Instant::now() < deadline {
            if self.exited() {
                return;
            }
            thread::sleep(Duration::from_millis(200));
        }
        self.kill();
    }

    pub fn restart(&self) {
        // The supervisor notices the exit and starts a fresh engine.
        self.kill();
    }

    fn record_error(&self, line: &str) {
        if let Some(msg) = line.strip_prefix("SAFESPACE_ENGINE_ERROR: ") {
            *self.last_error.lock().unwrap() = Some(msg.trim().to_string());
        }
    }
}

fn pipe_to_log<R: Read + Send + 'static>(src: R, path: PathBuf, errors_to: Option<Arc<Engine>>) {
    thread::spawn(move || {
        let mut file = OpenOptions::new().create(true).append(true).open(path).ok();
        for line in BufReader::new(src).lines().map_while(Result::ok) {
            if let Some(engine) = &errors_to {
                engine.record_error(&line);
            }
            if let Some(f) = file.as_mut() {
                let _ = writeln!(f, "{line}");
            }
        }
    });
}

fn free_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn random_key() -> String {
    let mut buf = [0u8; 32];
    getrandom::fill(&mut buf).expect("OS random number generator unavailable");
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

/// Minimal HTTP/1.1 client for the local engine: (status, body).
pub fn http(port: u16, method: &str, path: &str, key: Option<&str>) -> Option<(u16, String)> {
    if port == 0 {
        return None;
    }
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(10))).ok()?;
    let auth = key.map(|k| format!("X-SafeSpace-Key: {k}\r\n")).unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth}Content-Length: 0\r\nConnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).ok()?;
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).ok()?;
    let text = String::from_utf8_lossy(&raw);
    let status = text.split_whitespace().nth(1)?.parse().ok()?;
    let body = text.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default();
    Some((status, body))
}
