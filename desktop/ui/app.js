// Temporary SafeSpace dashboard for the desktop app.
// Talks to the engine at the URL and key the shell hands out (engine_info).

const tauri = window.__TAURI__;
let engine = { state: "starting", url: "", key: "", message: null, data_dir: "" };
let cameras = [];
let selectedAlert = null;

const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- engine link
async function loadEngineInfo() {
  if (tauri) {
    engine = await tauri.core.invoke("engine_info");
  } else {
    // Opened in a normal browser for testing: index.html?api=http://127.0.0.1:8000&key=...
    const q = new URLSearchParams(location.search);
    engine = { state: "ready", url: q.get("api") || "http://127.0.0.1:8000", key: q.get("key") || "", data_dir: "" };
  }
  renderEngine();
}

function renderEngine() {
  const el = $("engine-status");
  el.className = "status " + engine.state;
  const labels = {
    starting: "Starting engine...",
    restarting: "Restarting engine...",
    ready: "Monitoring",
    failed: "Engine stopped",
    stopped: "Engine stopped",
  };
  el.querySelector(".text").textContent = labels[engine.state] || engine.state;
  const bad = engine.state === "failed" || engine.state === "restarting";
  $("banner").classList.toggle("hidden", !bad);
  $("banner-text").textContent = engine.message || "";
  $("banner-restart").classList.toggle("hidden", engine.state !== "failed");
  $("data-dir").textContent = engine.data_dir ? "Clips and alerts are saved in " + engine.data_dir : "";
}

async function api(path, opts = {}) {
  const res = await fetch(engine.url + path, {
    ...opts,
    headers: { "X-SafeSpace-Key": engine.key, ...(opts.body ? { "Content-Type": "application/json" } : {}), ...(opts.headers || {}) },
  });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);
  return body;
}

const withKey = (path) => `${engine.url}${path}${path.includes("?") ? "&" : "?"}key=${encodeURIComponent(engine.key)}`;

// ---------------------------------------------------------------- cameras
function slug(name) {
  return name.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40) || "camera";
}

async function refreshCameras() {
  const data = await api("/cameras");
  const ids = data.cameras.map((c) => c.camera_id).join(",");
  const changed = ids !== cameras.map((c) => c.camera_id).join(",");
  cameras = data.cameras;
  const grid = $("camera-grid");
  if (changed) grid.replaceChildren();
  if (!cameras.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    empty.textContent = "No cameras yet. Add one below.";
    grid.replaceChildren(empty);
    return;
  }
  for (const c of cameras) {
    let card = grid.querySelector(`[data-id="${CSS.escape(c.camera_id)}"]`);
    if (!card) card = makeCameraCard(c, grid);
    const live = c.camera_active || c.camera_receiving;
    const img = card.querySelector("img");
    const want = live ? withKey(`/cameras/${encodeURIComponent(c.camera_id)}/feed`) : "";
    if (img.dataset.src !== want) {
      img.dataset.src = want;
      img.src = want || "data:,";
    }
    card.querySelector(".score").textContent = c.smoothed_avg_pct == null ? (live ? "warming up" : "offline") : `${c.smoothed_avg_pct}%`;
    card.classList.toggle("alerting", c.smoothed_avg_pct != null && c.smoothed_avg_pct >= c.alert_threshold);
    card.querySelector(".toggle").textContent = live ? "Disconnect" : "Reconnect";
  }
}

function makeCameraCard(c, grid) {
  const card = document.createElement("article");
  card.className = "cam";
  card.dataset.id = c.camera_id;
  const img = document.createElement("img");
  img.alt = `Live view of ${c.label}`;
  const meta = document.createElement("div");
  meta.className = "meta";
  const name = document.createElement("span");
  name.className = "name";
  name.textContent = c.label;
  const score = document.createElement("span");
  score.className = "score";
  meta.append(name, score);
  const actions = document.createElement("div");
  actions.className = "actions";
  const toggle = document.createElement("button");
  toggle.className = "btn toggle";
  toggle.addEventListener("click", () => toggleCamera(c.camera_id));
  const remove = document.createElement("button");
  remove.className = "btn danger";
  remove.textContent = "Remove";
  remove.addEventListener("click", () => removeCamera(c.camera_id));
  actions.append(toggle, remove);
  card.append(img, meta, actions);
  grid.append(card);
  return card;
}

async function toggleCamera(id) {
  const c = cameras.find((x) => x.camera_id === id);
  try {
    if (c && (c.camera_active || c.camera_receiving)) {
      await api(`/cameras/${encodeURIComponent(id)}/disconnect`, { method: "POST" });
    } else if (c && c.ip) {
      await api(`/cameras/${encodeURIComponent(id)}/connect`, {
        method: "POST",
        body: JSON.stringify({ ip: c.ip, port: c.port, path: c.path || "/video" }),
      });
    } else {
      await api(`/cameras/${encodeURIComponent(id)}/connect-webcam`, { method: "POST", body: JSON.stringify({ device_index: 0 }) });
    }
  } catch (err) {
    alertBox(err.message);
  }
  refreshCameras();
}

async function removeCamera(id) {
  try {
    await api(`/cameras/${encodeURIComponent(id)}`, { method: "DELETE" });
  } catch (err) {
    alertBox(err.message);
  }
  refreshCameras();
}

$("cam-source").addEventListener("change", (e) => {
  const phone = e.target.value === "phone";
  $("phone-fields").classList.toggle("hidden", !phone);
  $("webcam-fields").classList.toggle("hidden", phone);
});

$("add-camera").addEventListener("submit", async (e) => {
  e.preventDefault();
  const label = $("cam-name").value.trim();
  const id = slug(label);
  const msg = $("add-msg");
  msg.textContent = "Connecting...";
  try {
    if (!cameras.some((c) => c.camera_id === id)) {
      await api("/cameras", { method: "POST", body: JSON.stringify({ camera_id: id, label }) });
    }
    if ($("cam-source").value === "phone") {
      await api(`/cameras/${encodeURIComponent(id)}/connect`, {
        method: "POST",
        body: JSON.stringify({ ip: $("cam-ip").value.trim(), port: Number($("cam-port").value) || 8080, path: "/video" }),
      });
    } else {
      await api(`/cameras/${encodeURIComponent(id)}/connect-webcam`, {
        method: "POST",
        body: JSON.stringify({ device_index: Number($("cam-index").value) || 0 }),
      });
    }
    msg.textContent = "Connected.";
    e.target.reset();
    $("cam-source").dispatchEvent(new Event("change"));
  } catch (err) {
    msg.textContent = err.message;
  }
  refreshCameras();
});

// ---------------------------------------------------------------- alerts
async function refreshAlerts() {
  const data = await api("/alerts");
  $("alert-count").textContent = `${data.total_alerts} total`;
  const list = $("alert-list");
  list.replaceChildren();
  if (!data.recent.length) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = "No incidents so far.";
    list.append(li);
    return;
  }
  for (const a of data.recent) {
    const li = document.createElement("li");
    const cam = document.createElement("span");
    cam.className = "cam-id";
    cam.textContent = a.camera_id;
    const conf = document.createElement("span");
    conf.className = "conf";
    conf.textContent = `${Math.round(a.confidence)}%`;
    const when = document.createElement("span");
    when.className = "when";
    when.textContent = `${a.timestamp} · ${a.trigger || ""}${a.status && a.status !== "ready" ? " · " + a.status : ""}`;
    li.append(cam, conf, when);
    li.addEventListener("click", () => openAlert(a));
    list.append(li);
  }
}

function openAlert(a) {
  selectedAlert = a;
  $("player").classList.remove("hidden");
  $("player-title").textContent = `${a.camera_id} · ${a.timestamp}`;
  const v = $("player-video");
  if (a.evidence_url) {
    v.src = withKey(a.evidence_url);
  } else {
    v.removeAttribute("src");
    $("player-title").textContent += " · clip not available";
  }
}

for (const btn of [$("btn-confirm"), $("btn-false")]) {
  btn.addEventListener("click", async () => {
    if (!selectedAlert || !selectedAlert.evidence_url) return;
    const name = selectedAlert.evidence_url.split("/").pop();
    try {
      await api(`/review/label-evidence/${encodeURIComponent(name)}`, {
        method: "POST",
        body: JSON.stringify({ label: btn.dataset.label }),
      });
      $("player-title").textContent = `Saved as ${btn.dataset.label === "safe" ? "false alarm" : "confirmed incident"}`;
    } catch (err) {
      alertBox(err.message);
    }
  });
}

// ---------------------------------------------------------------- hardware
function renderHardware(p) {
  if (!p || !p.done) {
    $("hw-text").textContent = "Not checked yet. Run the check to see how many cameras this computer can watch.";
    $("capacity").textContent = "";
    return;
  }
  $("hw-text").textContent =
    `Runs the model on ${p.device.toUpperCase()} at ${p.ms_per_window} ms per window. ` +
    `This computer can watch about ${p.max_cameras} camera${p.max_cameras === 1 ? "" : "s"} at once.`;
  $("capacity").textContent = `${cameras.length} of about ${p.max_cameras} cameras`;
}

$("hw-run").addEventListener("click", async () => {
  $("hw-text").textContent = "Checking... this takes a few seconds.";
  try {
    renderHardware(await api("/desktop/hardware-check", { method: "POST" }));
  } catch (err) {
    $("hw-text").textContent = err.message;
  }
});

$("banner-restart").addEventListener("click", () => tauri && tauri.core.invoke("restart_engine"));

function alertBox(text) {
  $("add-msg").textContent = text;
}

// ---------------------------------------------------------------- loop
let started = false;
async function tick() {
  if (engine.state !== "ready") return;
  try {
    if (!started) {
      const hw = await api("/desktop/hardware-check");
      await refreshCameras();
      renderHardware(hw);
      if (!hw.done) $("hw-run").click(); // first launch: run the check once
      started = true;
    }
    await Promise.all([refreshCameras(), refreshAlerts()]);
  } catch (err) {
    console.warn(err);
  }
}

(async function init() {
  await loadEngineInfo();
  if (tauri) {
    tauri.event.listen("engine-status", (e) => {
      const wasReady = engine.state === "ready";
      engine = e.payload;
      if (!wasReady && engine.state === "ready") started = false;
      renderEngine();
      tick();
    });
  }
  tick();
  setInterval(tick, 2000);
})();
