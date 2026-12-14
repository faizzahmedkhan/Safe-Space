//! SafeSpace desktop shell: window, tray, notifications, and the engine process.

mod engine;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use engine::{Engine, EngineInfo};
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, RunEvent, WindowEvent};
use tauri_plugin_notification::NotificationExt;

/// The dashboard calls this to learn where the engine is and which key to send.
#[tauri::command]
fn engine_info(engine: tauri::State<'_, Arc<Engine>>) -> EngineInfo {
    engine.info()
}

/// Restart the engine, e.g. from an error banner.
#[tauri::command]
fn restart_engine(app: AppHandle, engine: tauri::State<'_, Arc<Engine>>) {
    let state = engine.info().state;
    if state == "failed" || state == "stopped" {
        engine.start(app);
    } else {
        engine.restart();
    }
}

fn show_main_window(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("main") {
        let _ = w.show();
        let _ = w.unminimize();
        let _ = w.set_focus();
    }
}

/// Poll the engine's alert list and raise an OS notification for each new incident.
/// Runs in the shell so notifications still arrive while the window is hidden.
fn watch_alerts(app: AppHandle, engine: Arc<Engine>) {
    thread::spawn(move || {
        let mut seen: Option<u64> = None;
        loop {
            thread::sleep(Duration::from_secs(3));
            if !engine.is_ready() {
                continue;
            }
            let Some((200, body)) = engine::http(engine.port(), "GET", "/alerts", Some(&engine.key)) else {
                continue;
            };
            let Ok(json) = serde_json::from_str::<serde_json::Value>(&body) else { continue };
            let total = json["total_alerts"].as_u64().unwrap_or(0);
            if let Some(prev) = seen {
                if total > prev {
                    let newest = &json["recent"][0];
                    let camera = newest["camera_id"].as_str().unwrap_or("a camera");
                    let confidence = newest["confidence"].as_f64().unwrap_or(0.0);
                    let _ = app
                        .notification()
                        .builder()
                        .title(format!("Possible incident on {camera}"))
                        .body(format!("Confidence {confidence:.0}%. Open SafeSpace to review the clip."))
                        .show();
                }
            }
            seen = Some(total);
        }
    });
}

pub fn run() {
    let hidden_hint_shown = Arc::new(AtomicBool::new(false));

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            // A second launch just brings the running app forward (one engine only).
            show_main_window(app);
        }))
        .plugin(tauri_plugin_notification::init())
        .invoke_handler(tauri::generate_handler![engine_info, restart_engine])
        .setup(|app| {
            // One fixed data folder for clips, alerts, settings and logs:
            // %APPDATA%\SafeSpace on Windows, ~/Library/Application Support/SafeSpace on macOS.
            let data_dir = app.path().data_dir()?.join("SafeSpace");
            std::fs::create_dir_all(&data_dir)?;
            let engine = Engine::new(data_dir);
            app.manage(Arc::clone(&engine));
            engine.start(app.handle().clone());
            watch_alerts(app.handle().clone(), engine);

            let open = MenuItem::with_id(app, "open", "Open SafeSpace", true, None::<&str>)?;
            let quit = MenuItem::with_id(app, "quit", "Quit SafeSpace", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&open, &quit])?;
            TrayIconBuilder::with_id("main")
                .icon(app.default_window_icon().cloned().expect("app icon missing"))
                .tooltip("SafeSpace is monitoring")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "open" => show_main_window(app),
                    "quit" => app.exit(0),
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click { button: MouseButton::Left, button_state: MouseButtonState::Up, .. } = event {
                        show_main_window(tray.app_handle());
                    }
                })
                .build(app)?;
            Ok(())
        })
        .on_window_event(move |window, event| {
            // Closing the window keeps monitoring in the tray; Quit is in the tray menu.
            if let WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
                if !hidden_hint_shown.swap(true, Ordering::SeqCst) {
                    let _ = window
                        .app_handle()
                        .notification()
                        .builder()
                        .title("SafeSpace is still monitoring")
                        .body("Cameras keep running in the background. Use the tray icon to open or quit.")
                        .show();
                }
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building SafeSpace");

    app.run(|app, event| {
        if let RunEvent::Exit = event {
            app.state::<Arc<Engine>>().stop();
        }
    });
}
