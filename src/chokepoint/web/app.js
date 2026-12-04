"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const escapeHTML = (value) => String(value ?? "").replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[character]));
const icon = (name) => `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;
const number = (value, decimals = 0) => Number.isFinite(Number(value)) && value !== null
  ? Number(value).toLocaleString(undefined, {maximumFractionDigits: decimals, minimumFractionDigits: decimals}) : "—";
const initials = (name) => String(name || "?").split(/\s+/).slice(0, 2).map((part) => part[0]).join("").toUpperCase();
const clone = (value) => JSON.parse(JSON.stringify(value));
const isRunning = (camera) => ["running", "starting", "reconnecting", "stopping"].includes(camera.status);

const app = {
  view: "overview", state: {cameras: [], events: [], runtime: {}, metrics: {}}, people: [],
  settings: null, settingsDirty: false, eventFilter: "all", connected: false, peopleError: "",
  polling: false, editingCamera: null, samples: [], webcam: null, captureTab: "upload",
  attendance: [], alerts: [], alertStatus: null, attendanceError: "", alertsError: "",
  recordsLoading: false, attendanceLoaded: false, alertsLoaded: false, alertFilter: "open",
  alertQuery: {q: "", day: "", event_type: ""}, editingPerson: null, enrollingIdentity: null,
  sessionRecords: [], sessionHistoryLoaded: false, sessionHistoryLoading: false,
  sessionHistoryError: "", sessionQuery: {q:"", day:""},
  sessionEntries: [], sessionEntriesLoading: false, sessionEntriesLoaded: false, sessionEntriesError: "",
  modelProfiles: [], connectionError: "", pollFailures: 0, nextPollAt: 0,
};

async function requestWithDeadline(path, options, consume, timeoutMs = 5000) {
  const controller = new AbortController();
  const upstream = options.signal;
  let timer, cancel;
  const deadline = new Promise((resolve, reject) => {
    cancel = () => { controller.abort(); reject(new Error("Request cancelled.")); };
    timer = setTimeout(() => {
      const error = new Error(options.method && !["GET", "HEAD"].includes(options.method.toUpperCase())
        ? "The request timed out. It may still finish on the server; check its status before trying again."
        : "The local server did not respond in time.");
      error.code = "REQUEST_TIMEOUT";
      // Reject first so an abort rejection cannot hide the useful timeout text.
      reject(error);
      controller.abort();
    }, timeoutMs);
  });
  upstream?.addEventListener("abort", cancel, {once: true});
  if (upstream?.aborted) cancel();
  try {
    if (upstream?.aborted) return await deadline;
    return await Promise.race([
      fetch(path, {...options, signal: controller.signal}).then(consume), deadline,
    ]);
  } finally {
    clearTimeout(timer);
    upstream?.removeEventListener("abort", cancel);
  }
}

async function api(path, options = {}, timeoutMs = null) {
  return requestWithDeadline(path, {...options, headers: {
    ...(options.body && !(options.body instanceof FormData) ? {"Content-Type": "application/json"} : {}),
    ...options.headers,
  }}, async (response) => {
    if (!response.ok) {
      let message = `Request failed (${response.status}).`;
      let details = null;
      try {
        const error = await response.json();
        details = error.detail;
        if (Array.isArray(error.detail)) {
          message = error.detail.map((item) => `${(item.loc || []).filter((part) => part !== "body").join(" · ")}: ${item.msg}`).join("\n");
        } else message = error.detail || error.message || message;
      } catch { /* Preserve the HTTP status if the server returned no JSON. */ }
      const error = new Error(String(message));
      error.status = response.status;
      error.details = details;
      throw error;
    }
    if (response.status === 204) return null;
    return response.json();
  }, timeoutMs ?? (options.method && !["GET", "HEAD"].includes(options.method.toUpperCase()) ? 30000 : 5000));
}

function toast(message, error = false) {
  const element = document.createElement("div");
  element.className = `toast${error ? " error" : ""}`;
  element.innerHTML = `${icon(error ? "info" : "check")}<span>${escapeHTML(message)}</span><button aria-label="Dismiss notification">${icon("close")}</button>`;
  element.querySelector("button").addEventListener("click", () => element.remove());
  $("#toast-stack").append(element);
  setTimeout(() => element.remove(), error ? 10000 : 5000);
}

function inlineError(id, error) {
  const element = $(id);
  element.textContent = error ? String(error.message || error) : "";
  element.hidden = !error;
}

function openDialog(id) {
  const dialog = $(id);
  dialog.showModal();
  requestAnimationFrame(() => $("input:not([type=checkbox]),select,button", dialog)?.focus());
}

function confirmAction(title, message, label = "Continue", danger = false) {
  return new Promise((resolve) => {
    const dialog = $("#confirm-dialog");
    $("#confirm-title").textContent = title;
    $("#confirm-message").textContent = message;
    $("#confirm-submit").textContent = label;
    $("#confirm-submit").className = `button ${danger ? "danger" : "primary"}`;
    dialog.returnValue = "cancel";
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "confirm"), {once: true});
    dialog.showModal();
    $("button[value=cancel]", dialog).focus();
  });
}

function navigate(view, updateHash = true) {
  if (!["overview", "cameras", "people", "attendance", "alerts", "facility", "sessions", "performance", "tracking", "activity"].includes(view)) view = "overview";
  if (app.view !== view) void closeCameraFullscreen(false);
  if (app.view !== view && $("#enroll-dialog").open) $("#enroll-dialog").close();
  if (app.view === "alerts" && view !== "alerts") {
    $$("#alerts-list img").forEach((image) => image.removeAttribute("src"));
    $("#alerts-list").dataset.renderKey = "";
  }
  stopWebcam();
  app.view = view;
  $$(".page-view").forEach((section) => { section.hidden = section.id !== `view-${view}`; });
  $$(".navigation [data-view]").forEach((item) => {
    item.classList.toggle("active", item.dataset.view === view);
    if (item.dataset.view === view) item.setAttribute("aria-current", "page");
    else item.removeAttribute("aria-current");
  });
  $("#breadcrumb-view").textContent = view === "sessions" ? "Audit Log" : view[0].toUpperCase() + view.slice(1);
  $("#sidebar").classList.remove("open");
  window.scrollTo?.({top: 0});
  if (updateHash && location.hash !== `#${view}`) history.replaceState(null, "", `#${view}`);
  if (view === "activity") renderEvents();
  if (view === "people") { renderPeople(); refreshClasses(); }
  if (view === "attendance") renderAttendance();
  if (view === "alerts") renderAlerts();
  if (view === "sessions") { renderSessionAuditActive(); refreshSessionHistory(); }
  refreshSessionEntries();
  if (view === "tracking") renderTrackingCameras();
  refreshRecords();
  renderCameraGrids();
}

function setConnection(connected) {
  app.connected = connected;
  const badge = $("#connection-badge");
  badge.classList.toggle("offline", !connected);
  if (!connected) clearAllPreviews();
  badge.innerHTML = `<i class="status-dot${connected ? "" : " offline"}"></i>${connected ? "System online" : "Server unavailable"}`;
  $("#last-sync").textContent = connected
    ? `Synced ${new Date().toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"})}`
    : "Reconnecting to local server…";
}

async function refresh() {
  if (app.polling || Date.now() < app.nextPollAt) return;
  app.polling = true;
  try {
    const [state, people] = await Promise.allSettled([api("/api/state"), api("/api/people")]);
    if (state.status === "rejected") throw state.reason;
    app.state = state.value;
    if (people.status === "fulfilled") {
      app.people = people.value.people || [];
      app.peopleError = "";
    } else {
      app.people = [];
      app.peopleError = people.reason.message;
    }
    app.connectionError = "";
    app.pollFailures = 0;
    app.nextPollAt = 0;
    setConnection(true);
    if (!app.settings) {
      try { app.settings = await api("/api/settings"); renderSettings(); }
      catch { /* The next successful poll retries settings without erasing form edits. */ }
    }
    renderState();
    await refreshRecords();
    await refreshSessionEntries();
    if (app.view === "sessions") await refreshSessionHistory();
    if (app.view === "tracking") { renderTrackingCameras(); await refreshTrackingStatus(); }
  } catch (error) {
    app.connectionError = error.message || "The local server is unavailable.";
    app.pollFailures += 1;
    app.nextPollAt = Date.now() + Math.min(15000, 1000 * 2 ** Math.min(app.pollFailures, 4));
    setConnection(false);
    renderBanner();
  } finally { app.polling = false; }
}

function renderState() {
  const {cameras = [], metrics = {}, runtime = {}} = app.state;
  const active = Number(metrics.running_cameras || 0);
  $("#metric-cameras").textContent = number(active);
  $("#metric-cameras-note").textContent = active ? `${active} ${active === 1 ? "stream" : "streams"} processing` : "No streams running";
  $("#metric-fps").textContent = active ? number(metrics.total_fps, 1) : "—";
  $("#metric-latency").textContent = active && metrics.avg_pipeline_ms != null ? number(metrics.avg_pipeline_ms, 1) : "—";
  $("#metric-people").textContent = number(runtime.enrolled_count ?? app.people.length);
  $("#nav-camera-count").textContent = cameras.length;
  $("#overview-camera-count").textContent = cameras.length;
  $("#cameras-total").textContent = cameras.length;
  const providers = runtime.active_providers || [];
  const initialization = modelInitializationInfo();
  const device = initialization ? initialization.label : providers.some((provider) => provider.includes("CUDA")) ? "NVIDIA GPU · CUDA"
    : providers.some((provider) => provider.includes("CPU")) ? "CPU inference"
      : runtime.models_ready ? "Ready to initialize" : "Models required";
  $("#engine-device").textContent = device;
  $("#engine-dot").className = `status-dot${runtime.models_ready ? "" : " warning"}`;
  $("#performance-device").textContent = device;
  $("#provider-description").textContent = initialization ? initialization.summary : runtime.models_loaded
    ? `Active · ${String(runtime.requested_device || "cpu").toUpperCase()}`
    : "Models load when needed.";
  $("#provider-chips").innerHTML = (runtime.available_providers || []).filter((provider) => !provider.includes("Tensorrt")).map((provider) =>
    `<span class="provider-chip${providers.includes(provider) ? " active" : ""}">${escapeHTML(provider.replace("ExecutionProvider", ""))}${providers.includes(provider) ? " · active" : ""}</span>`
  ).join("") + `<span class="provider-chip">CPU ${number(metrics.cpu_percent, 1)}%</span><span class="provider-chip">RAM ${number(metrics.memory_mb, 0)} MB</span>`;
  renderAccelerationStatus();
  renderRuntimeDeviceOverride();
  $("#settings-save").textContent = active ? "Apply & restart cameras" : "Apply changes";
  const acquisition = Number(app.settings?.app?.recognition?.acquisition_every_n_frames ?? 1);
  $("#recognition-acquisition-note").textContent = `New faces collect recognition samples every ${acquisition === 1 ? "accepted frame" : `${number(acquisition)} processed frames while verifying`}. Clear, front-facing crops help brief appearances reach a decision; rejected crops do not count.`;
  renderBanner();
  renderPerformanceDiagnostics();
  renderCameraGrids();
  renderPeople();
  renderEvents();
  window.facilityUI?.render(app.state);
  const sessionNav = $('.navigation [data-view="sessions"]');
  if (sessionNav) sessionNav.hidden = !app.settings?.app?.sessions;
  renderSessionPanel();
  if (app.view === "sessions") renderSessionAuditActive();
}

function renderSessionPanel() {
  const panel = $("#session-panel");
  if (!panel) return;
  const sessions = app.state.sessions;
  if (!sessions) { panel.hidden = true; panel.innerHTML = ""; return; }
  panel.hidden = false;
  panel.classList.add("panel", "session-panel");
  const focused = document.activeElement;
  const focusTarget = focused?.tagName === "SUMMARY" && panel.contains(focused)
    ? ".session-disclosure > summary"
    : focused?.dataset?.view === "sessions" && panel.contains(focused)
      ? '[data-view="sessions"]' : null;
  const expanded = $("details", panel)?.open === true;
  const rows = Array.isArray(sessions.people) ? sessions.people : [];
  const ttl = Number(sessions.timeout_seconds ?? app.settings?.app?.sessions?.ttl_seconds ?? 900);
  const minutes = Math.max(1, Math.round(ttl / 60));
  const mode = app.settings?.app?.sessions?.record_mode || "expiry_only";
  panel.innerHTML = `<details class="overview-disclosure session-disclosure"${expanded ? " open" : ""}><summary><span class="overview-summary-title">Active sessions <span class="count-pill">${number(sessions.count ?? rows.length)}</span></span><span class="overview-summary-meta">${number(minutes)} minutes</span></summary><div class="overview-disclosure-body"><div class="presence-detail-heading"><p class="field-help">Retained after the last sighting. Physical presence is estimated.</p><button class="text-button" data-view="sessions">Session history${icon("arrow")}</button></div><div class="session-summary"><span>${mode === "expiry_only" ? "Entries saved immediately; summaries saved when sessions end" : "Daily attendance and session summaries enabled"}</span><span>${number(sessions.stats?.rejoin_hits || 0)} re-links · ${number(sessions.pending_expired || 0)} awaiting storage</span></div>${rows.length ? `<div class="table-scroll"><table class="event-table"><thead><tr><th>Person</th><th>Role / session</th><th>Last sighting</th><th>Expires in</th></tr></thead><tbody>${rows.slice(0,100).map((person) => `<tr><td><strong>${escapeHTML(person.name || person.profile?.name || person.identity)}</strong><small>${escapeHTML(person.student_id || person.profile?.student_id || person.identity)}</small></td><td>${escapeHTML(person.role || person.profile?.role || "Student")}<small>${escapeHTML(person.lab_session || person.profile?.lab_session || "All sessions")}</small></td><td>${number(person.seconds_since_seen,1)}s</td><td>${number(Math.max(0,Number(person.expires_in_seconds || 0)),0)}s${person.rejoin_eligible === false ? " · Re-link disabled" : ""}</td></tr>`).join("")}</tbody></table></div>` : '<p class="field-help">No active sessions.</p>'}</div></details>`;
  if (focusTarget) $(focusTarget, panel)?.focus({preventScroll: true});
}

function renderSessionAuditActive() {
  const host = $("#sessions-active");
  if (!host) return;
  const sessions = app.state.sessions;
  if (!sessions) {
    host.innerHTML = '<div class="section-heading"><h2>Active sessions · saved</h2></div><p class="field-help">Session status is unavailable. Waiting for the dashboard to sync.</p>';
    return;
  }
  const options = app.settings?.app?.sessions;
  const enabled = sessions.enabled ?? options?.enabled;
  const ttl = Number(sessions.ttl_seconds ?? sessions.timeout_seconds ?? options?.ttl_seconds);
  const ttlLabel = Number.isFinite(ttl) && ttl > 0
    ? ttl % 60 === 0 ? `${number(ttl / 60)} minutes` : `${number(ttl)} seconds`
    : "configured window";
  const rows = Array.isArray(sessions.people) ? sessions.people : [];
  const status = enabled === false ? "Disabled" : enabled === true ? "Enabled" : "Status unavailable";
  const explanation = enabled === false
    ? "Session deduplication is disabled. Existing active entries remain until expiry; new sightings are not added to this cache. Enable live session matching in Performance to use it."
    : enabled === true
      ? "Returning after five seconds keeps the same session entry when recognition confirms the same person before the inactivity TTL expires. Each accepted sighting refreshes that window."
      : "When enabled, recognition within the inactivity TTL keeps the same session entry and refreshes its last sighting.";
  host.innerHTML = `<div class="section-heading"><h2>Active sessions · saved</h2><span class="count-pill">${number(sessions.count ?? rows.length)}</span></div>
    <div class="session-summary"><strong>${status}</strong><span>Inactivity window: ${ttlLabel}</span><span>${number(sessions.stats?.sessions_started ?? null)} sessions started</span><span>${number(sessions.stats?.duplicate_entries_suppressed ?? null)} duplicate entries suppressed</span></div>
    <p class="field-help">${explanation}</p>
    <p class="session-expiry-note">Entries are saved immediately and active sessions recover after an unexpected restart. Fresh face verification is required before recognizing a returning person. Sessions finish after inactivity or when the dashboard closes. Exit times are estimates based on the last verified sighting.</p>
    <div class="table-scroll"><table class="event-table"><thead><tr><th>Person</th><th>Session</th><th>First seen</th><th>Last seen</th><th>Expires in</th><th>Duplicate entries suppressed</th></tr></thead><tbody>${rows.length ? rows.slice(0, 100).map((person) => `<tr class="session-audit-row"><td><strong>${escapeHTML(person.name || person.profile?.name || person.identity)}</strong><small>${escapeHTML(person.student_id || person.profile?.student_id || person.identity)}</small></td><td><span>Active · saved</span><code class="session-audit-id">${escapeHTML(person.session_id || "—")}</code></td><td>${eventTime(person.first_seen)}</td><td>${eventTime(person.last_seen)}</td><td>${person.expires_in_seconds == null ? "—" : `${number(Math.max(0, Number(person.expires_in_seconds)))}s`}</td><td>${number(person.duplicate_entries_suppressed ?? null)}</td></tr>`).join("") : `<tr><td class="table-empty" colspan="6">${enabled === false ? "No active entries. Session deduplication is disabled." : enabled === true ? "No active sessions. A permitted, recognized person will create one entry." : "No active entries reported."}</td></tr>`}</tbody></table></div>
    ${rows.length > 100 ? `<p class="field-help">Showing 100 of ${number(rows.length)} active sessions.</p>` : ""}`;
}

function sessionHistoryHost() {
  const host = $("#sessions-history");
  if (!host) return null;
  if (!host.dataset.mounted) {
    host.dataset.mounted = "true";
    host.classList.add("panel", "session-records");
    host.innerHTML = `<div id="session-entered"></div><div class="section-heading"><h2>Completed sessions · saved</h2><a class="button secondary" href="/api/sessions.csv" download>Export completed CSV</a></div><p class="session-expiry-note">Expiry means no accepted sighting occurred within the configured TTL. It does not confirm a physical exit. Search and completion-day filters apply only to completed summaries below. CSV exports the latest 10,000 completed summaries, regardless of these filters.</p><form id="session-history-form" class="session-history-filters"><input type="search" id="session-history-search" maxlength="160" placeholder="Search person, ID, role or session" aria-label="Search completed session history"><label class="record-date">Completion day<input type="date" id="session-history-day"></label><button class="button secondary" type="submit">Search completed</button><button class="text-button" id="session-history-clear" type="button">Clear</button></form><p class="field-help" id="session-history-count">Loading…</p><p class="form-error" id="session-history-error" role="alert" hidden></p><div class="table-scroll"><table class="event-table"><thead><tr><th>Person</th><th>Session</th><th>First seen</th><th>Exit time (estimated)</th><th>Duration</th><th>Result</th></tr></thead><tbody id="session-history-body"></tbody></table></div>`;
    $("#session-history-form").addEventListener("submit", (event) => {
      event.preventDefault();
      app.sessionQuery = {q: $("#session-history-search").value.trim(), day: $("#session-history-day").value};
      refreshSessionHistory();
    });
    $("#session-history-clear").addEventListener("click", () => {
      $("#session-history-form").reset();
      app.sessionQuery = {q:"",day:""};
      refreshSessionHistory();
    });
  }
  return host;
}

function sessionHistoryPath() {
  const parts = Object.entries(app.sessionQuery).filter(([,value]) => value)
    .map(([key,value]) => `${key}=${encodeURIComponent(value)}`);
  return `/api/sessions${parts.length ? `?${parts.join("&")}` : ""}`;
}

function renderSessionHistory() {
  if (!sessionHistoryHost()) return;
  inlineError("#session-history-error", app.sessionHistoryError);
  const rows = app.sessionRecords;
  $("#session-history-count").textContent = `${number(rows.length)} completed summaries loaded`;
  $("#session-history-body").innerHTML = rows.length ? rows.map((row) => `<tr><td><strong>${escapeHTML(row.profile?.name || row.identity)}</strong><small>${escapeHTML(row.profile?.student_id || row.identity)} · ${escapeHTML(row.profile?.role || "Student")} · ${escapeHTML(row.profile?.lab_session || "No assigned session")}</small></td><td><code class="session-audit-id">${escapeHTML(row.session_id || "—")}</code></td><td>${eventTime(row.first_seen)}</td><td>${eventTime(row.exit_time || row.last_seen)}<small>Last verified sighting</small></td><td>${sessionDuration(row.duration_seconds ?? ((new Date(row.last_seen) - new Date(row.first_seen)) / 1000))}</td><td>Completed · saved<small>${row.end_reason === "shutdown" ? "Dashboard closed" : "Inactivity window ended"} · physical exit unconfirmed</small></td></tr>`).join("") : `<tr><td class="table-empty" colspan="6">${app.sessionHistoryError ? "Could not load saved summaries." : app.sessionHistoryLoaded ? "No completed sessions match these filters." : "Loading saved summaries…"}</td></tr>`;
  renderSessionEntries();
}

function sessionDuration(value) {
  const seconds = Number(value);
  if (!Number.isFinite(seconds) || seconds < 0) return "—";
  const rounded = Math.floor(seconds);
  return `${number(Math.floor(rounded / 60))}m ${number(rounded % 60)}s`;
}

function isSessionEntry(event) {
  return event.event === "ENTERED" || event.event_type === "session_entered"
    || (event.type === "authorized" && !!event.presence_session_id);
}

function activityEvents() {
  const entries = new Map(), other = [];
  for (const event of [...app.sessionEntries, ...(app.state.events || [])]) {
    if (!isSessionEntry(event)) { other.push(event); continue; }
    const key = event.presence_session_id || event.session_id || event.id;
    entries.set(key, {...event, ...entries.get(key)});
  }
  return [...entries.values(), ...other].sort((a, b) => new Date(b.time) - new Date(a.time));
}

function renderSessionEntries() {
  const host = $("#session-entered");
  if (!host) return;
  const rows = activityEvents().filter(isSessionEntry);
  host.innerHTML = `<div class="section-heading"><h2>Entered · saved</h2><span class="count-pill">${number(rows.length)}</span></div><p class="field-help">Saved as soon as a permitted person is verified. Returning within the inactivity window keeps the same entry, including after an unexpected restart.</p>${app.sessionEntriesError ? `<p class="form-error" role="alert">${escapeHTML(app.sessionEntriesError)}</p>` : ""}<div class="table-scroll"><table class="event-table"><thead><tr><th>Person</th><th>Entry</th><th>Time</th><th>Camera</th><th>Session</th></tr></thead><tbody>${rows.length ? rows.map((row) => `<tr class="session-entered-row"><td><strong>${escapeHTML(row.profile?.name || row.identity)}</strong><small>${escapeHTML(row.profile?.student_id || row.identity)}</small></td><td>ENTERED</td><td>${eventTime(row.first_seen || row.time)}</td><td>${escapeHTML(row.camera_name || row.cameras?.[0]?.camera_name || "Workspace")}</td><td><code class="session-audit-id">${escapeHTML(row.presence_session_id || row.session_id || row.id)}</code></td></tr>`).join("") : `<tr><td class="table-empty" colspan="5">${app.sessionEntriesLoaded ? "No saved entries yet." : "Loading saved entries…"}</td></tr>`}</tbody></table></div>`;
}

async function refreshSessionEntries() {
  if (document.hidden || !["overview", "activity", "sessions"].includes(app.view) || app.sessionEntriesLoading) return;
  app.sessionEntriesLoading = true;
  try {
    const response = await api("/api/sessions?limit=200");
    app.sessionEntries = Array.isArray(response.entered) ? response.entered : [];
    app.sessionEntriesLoaded = true;
    app.sessionEntriesError = "";
  } catch (error) { app.sessionEntriesError = error.message; }
  finally {
    app.sessionEntriesLoading = false;
    renderEvents();
    if (app.view === "sessions") { sessionHistoryHost(); renderSessionEntries(); }
  }
}

async function refreshSessionHistory() {
  if (document.hidden || app.view !== "sessions" || app.sessionHistoryLoading || !sessionHistoryHost()) return;
  app.sessionHistoryLoading = true;
  const path = sessionHistoryPath();
  try {
    const response = await api(path);
    if (path !== sessionHistoryPath()) return;
    app.sessionRecords = Array.isArray(response.sessions) ? response.sessions : [];
    app.sessionHistoryLoaded = true;
    app.sessionHistoryError = "";
  } catch (error) { app.sessionHistoryError = error.message; }
  finally {
    app.sessionHistoryLoading = false;
    if (app.view === "sessions") renderSessionHistory();
  }
}

function renderPerformanceDiagnostics() {
  const options = app.settings?.runtime;
  $("#performance-budget").textContent = options
    ? `Limits: ${number(options.target_fps)} capture FPS · ${number(options.preview_fps)} preview FPS · inference every ${number(options.inference_stride ?? 3)} frames` : "";
  const cameras = app.state.cameras || [];
  const active = cameras.filter((camera) => ["running", "starting", "reconnecting"].includes(camera.status));
  const summary = $("#performance-summary-body");
  if (summary) summary.innerHTML = active.length ? active.map((camera) => `<tr><td><strong>${escapeHTML(camera.name)}</strong></td><td>${number(camera.source_fps, 1)}</td><td class="processing-rate">${number(camera.inference_fps ?? camera.fps, 1)}</td><td>${number(camera.preview_fps, 1)}</td><td>${camera.timing_p95_ms?.decode_to_publish == null ? "—" : `${number(camera.timing_p95_ms.decode_to_publish, 0)} ms`}</td></tr>`).join("") : '<tr><td colspan="5" class="performance-idle">No cameras running.</td></tr>';
  const milliseconds = (value) => value == null ? "—" : `${number(value, 1)} ms`;
  $("#performance-camera-body").innerHTML = cameras.length ? cameras.map((camera) => {
    const timing = camera.timing_p95_ms || {};
    const incoming = camera.source_fps == null ? "—" : `${number(camera.source_fps, 1)} FPS`;
    return `<tr><td><strong>${escapeHTML(camera.name)}</strong><small>${escapeHTML(camera.status)}</small></td><td>${incoming}</td><td>${number(camera.inference_fps ?? camera.fps, 1)} FPS</td><td>${number(camera.preview_fps, 1)} FPS</td><td>${milliseconds(timing.detect_roi)}</td><td>${milliseconds(timing.body_detect)}</td><td>${milliseconds(timing.recognize_match)}</td><td>${milliseconds(timing.body_reid)}</td><td>${milliseconds(timing.model_queue_wait)}</td><td>${milliseconds(timing.preview_encode)}</td><td>${milliseconds(timing.decode_to_publish)}</td><td>${number(camera.dropped_sequences)}</td><td>${number(camera.inference_stride ?? options?.inference_stride ?? 3)}</td><td>${number(camera.stride_skipped_frames ?? 0)}</td><td>${number(camera.inference_queue_dropped ?? 0)}</td><td>${number(camera.motion_skipped_frames ?? 0)}<small>${escapeHTML(camera.motion_reason || "")}</small></td></tr>`;
  }).join("") : '<tr><td colspan="16">Start a camera to measure its stages.</td></tr>';
}

function renderAccelerationStatus() {
  const runtime = app.state.runtime || {};
  const batching = $("[data-batching-status]");
  if (batching) {
    const status = runtime.batching;
    const models = [status?.face, status?.body].filter((item) => item && typeof item === "object");
    const batches = models.reduce((total, item) => total + Number(item.batches || 0), 0);
    const frames = models.reduce((total, item) => total + Number(item.frames || 0), 0);
    const largest = Math.max(0, ...models.map((item) => Number(item.max_batch_size_seen || 0)));
    batching.textContent = !status ? "Batch statistics appear after the server initializes its detectors."
      : !status.enabled ? "GPU batching is off."
        : batches ? `${number(frames)} frames in ${number(batches)} model calls · largest batch ${number(largest)}.`
          : "Batching enabled; waiting for camera frames.";
  }
}

function modelInitializationInfo() {
  const status = app.state.runtime?.model_initialization;
  if (!status || !["preparing", "loading"].includes(status.state)) return null;
  const label = status.state === "preparing" ? "Preparing AI models" : "Loading AI models";
  const stages = {detector: "Face detector", recognizer: "Face recognizer", body_detector: "Body detector", building_face_models: "Face engine build", building_body_models: "Body engine build", warming_face: "Face engine check", warming_body: "Body engine check", warming_recognition: "Recognition engine check", warming_body_reid: "Appearance engine check", loading_models: "Loading engines"};
  const stage = stages[status.stage] || "Model setup";
  const elapsed = Number.isFinite(Number(status.elapsed_seconds)) ? Math.max(0, Number(status.elapsed_seconds)) : 0;
  const summary = `${stage} · ${number(elapsed)} s`;
  const message = typeof status.message === "string" && status.message ? status.message
    : "First-time setup can take several minutes. You can stop the camera to cancel.";
  return {label, summary, detail: `${summary}. ${message}`};
}

function renderBanner() {
  const banner = $("#system-banner");
  const runtime = app.state.runtime || {};
  if (!app.connected) {
    banner.hidden = false;
    banner.className = "system-banner error";
    banner.innerHTML = `${icon("info")}<div><strong>Local server connection interrupted</strong>${escapeHTML(app.connectionError || "The local server is unavailable.")} The console will reconnect automatically. Displayed observations may be out of date.</div>`;
    return;
  }
  const initialization = modelInitializationInfo();
  if (initialization) {
    banner.hidden = false;
    banner.className = "system-banner";
    banner.innerHTML = `${icon("info")}<div><strong>${escapeHTML(initialization.label)}</strong>${escapeHTML(initialization.detail)}</div>`;
    return;
  }
  if (runtime.models_ready && !(runtime.model_errors || []).length) { banner.hidden = true; return; }
  const errors = runtime.model_errors || [];
  const detector = app.settings?.app?.detector?.path;
  const recognizer = app.settings?.app?.recognition?.path;
  banner.className = "system-banner";
  banner.hidden = false;
  banner.innerHTML = `${icon("info")}<div><strong>${runtime.models_ready ? "Model runtime needs attention" : "One more step: connect your models"}</strong>${errors.length ? errors.map(escapeHTML).join("<br>") : "Add the SCRFD keypoint detector and a compatible face recognition ONNX model to begin."}${!runtime.models_ready && detector ? `<br>Detector: <code>${escapeHTML(detector)}</code><br>Recognizer: <code>${escapeHTML(recognizer)}</code>` : ""}<div class="banner-actions"><button class="text-button" data-view="performance">Review model settings ${icon("arrow")}</button><button class="text-button" data-action="model-help">Setup guide ${icon("info")}</button></div></div>`;
}

const gridMaps = new Map();
let cameraFullscreen = null;

function updateCameraFullscreenButton(card, expanded) {
  const button = $("[data-action=fullscreen-camera]", card);
  const name = $(".camera-title", card).textContent || "Camera";
  button.innerHTML = `${icon(expanded ? "close" : "expand")}<span>${expanded ? "Exit fullscreen" : "Fullscreen"}</span>`;
  button.setAttribute("aria-label", `${expanded ? "Exit fullscreen for" : "View fullscreen:"} ${name}`);
  button.setAttribute("aria-pressed", String(expanded));
  button.title = expanded ? "Exit fullscreen (Esc)" : `View ${name} fullscreen`;
  $(".camera-fullscreen-name", card).textContent = name;
}

function finishCameraFullscreen(session) {
  if (cameraFullscreen !== session) return;
  cameraFullscreen = null;
  session.card.classList.remove("camera-expanded");
  session.card.removeAttribute("role");
  session.card.removeAttribute("aria-modal");
  session.card.removeAttribute("aria-label");
  document.body.classList.remove("camera-fullscreen-open");
  updateCameraFullscreenButton(session.card, false);
  if (session.restoreFocus && session.trigger.isConnected) session.trigger.focus({preventScroll: true});
}

async function closeCameraFullscreen(restoreFocus = true) {
  const session = cameraFullscreen;
  if (!session) return true;
  session.restoreFocus = restoreFocus;
  if (document.fullscreenElement === session.card && document.exitFullscreen) {
    try { await document.exitFullscreen(); }
    catch {
      if (restoreFocus && session.card.isConnected) {
        $(".camera-fullscreen-help", session.card).textContent = "Press Esc to exit fullscreen";
        return false;
      }
    }
  }
  finishCameraFullscreen(session);
  return true;
}

async function toggleCameraFullscreen(button) {
  const card = button.closest(".camera-card");
  if (!card || !card.isConnected) return;
  if (cameraFullscreen?.card === card) { await closeCameraFullscreen(); return; }
  if (cameraFullscreen && !await closeCameraFullscreen(false)) return;
  const session = {card, trigger: button, native: false, restoreFocus: true};
  cameraFullscreen = session;
  card.classList.add("camera-expanded");
  card.setAttribute("role", "dialog");
  card.setAttribute("aria-modal", "true");
  card.setAttribute("aria-label", `${$(".camera-title", card).textContent || "Camera"} fullscreen`);
  document.body.classList.add("camera-fullscreen-open");
  updateCameraFullscreenButton(card, true);
  $(".camera-fullscreen-help", card).textContent = "Esc to close";
  button.focus({preventScroll: true});
  // Keep the same card, image request, and SVG in their grid. If fullscreen is
  // unavailable, the fixed-position expanded card still fills the browser.
  if (!card.requestFullscreen || document.fullscreenEnabled === false) return;
  try {
    await card.requestFullscreen();
    if (cameraFullscreen === session) session.native = document.fullscreenElement === card;
    else if (document.fullscreenElement === card) await document.exitFullscreen();
  } catch {
    if (cameraFullscreen === session) $(".camera-fullscreen-help", card).textContent = "Expanded view · Esc to close";
  }
}

document.addEventListener("fullscreenchange", () => {
  const session = cameraFullscreen;
  if (!session) return;
  if (document.fullscreenElement === session.card) session.native = true;
  else if (session.native) finishCameraFullscreen(session);
});
document.addEventListener("keydown", (event) => {
  if (!cameraFullscreen) return;
  if (event.key === "Escape") { event.preventDefault(); void closeCameraFullscreen(); }
  // Only the exit button is interactive in the expanded view. Keep keyboard
  // focus there, including browsers that use the fixed-position fallback.
  if (event.key === "Tab") { event.preventDefault(); cameraFullscreen.trigger.focus({preventScroll: true}); }
});
document.addEventListener("focusin", (event) => {
  if (cameraFullscreen && !cameraFullscreen.card.contains(event.target)) cameraFullscreen.trigger.focus({preventScroll: true});
});

function clearCardPreview(card) {
  card._previewGeneration = (card._previewGeneration || 0) + 1;
  card._previewRequest?.controller.abort();
  card._previewRequest = null;
  clearTimeout(card._pendingPreview?.decodeTimer);
  card._previewError = "";
  card._previewRetryAt = 0;
  card._finishedPreviewFetched = false;
  const image = $("img", card);
  image.dataset.loading = "";
  image.removeAttribute("src");
  image.hidden = true;
  if (card._pendingPreview?.url) URL.revokeObjectURL(card._pendingPreview.url);
  if (card._previewURL) URL.revokeObjectURL(card._previewURL);
  card._pendingPreview = card._previewURL = card._overlayMetadata = null;
  $(".camera-media", card).hidden = true;
  $(".preview-empty", card).hidden = false;
  window.previewOverlays?.clear($(".camera-overlay", card));
}

function clearAllPreviews() {
  for (const map of gridMaps.values()) for (const card of map.values()) clearCardPreview(card);
}

function previewRequestIsCurrent(card, request) {
  const grid = app.view === "overview" ? "overview-camera-grid" : app.view === "cameras" ? "camera-grid" : "";
  return !document.hidden && app.connected && card.isConnected !== false
    && card.dataset.previewActive === "true" && card.dataset.grid === grid
    && card._previewGeneration === request.generation && card.dataset.epoch === request.epoch;
}

function finishPreview(card, image) {
  const pending = card._pendingPreview;
  if (!pending || card._previewRequest !== pending) return;
  clearTimeout(pending.decodeTimer);
  card._pendingPreview = null;
  card._previewRequest = null;
  image.dataset.loading = "";
  if (!previewRequestIsCurrent(card, pending)) { URL.revokeObjectURL(pending.url); return; }
  if (card._previewURL) URL.revokeObjectURL(card._previewURL);
  card._previewURL = pending.url;
  card._overlayMetadata = pending.metadata;
  card._previewError = "";
  card._previewRetryAt = 0;
  if (pending.final) card._finishedPreviewFetched = true;
  window.previewOverlays?.draw($(".camera-overlay", card), pending.metadata);
  image.hidden = false;
  $(".camera-media", card).hidden = false;
  $(".preview-empty", card).hidden = true;
}
function renderCameraGrids() {
  const cameras = app.state.cameras || [];
  for (const id of ["overview-camera-grid", "camera-grid"]) {
    const grid = $(`#${id}`);
    if (!gridMaps.has(id)) gridMaps.set(id, new Map());
    const map = gridMaps.get(id);
    for (const [key, card] of map) {
      if (!cameras.some((camera) => camera.id === key)) {
        if (cameraFullscreen?.card === card) void closeCameraFullscreen(false);
        clearCardPreview(card); card.remove(); map.delete(key);
      }
    }
    if (!cameras.length) {
      if (!$(".empty-state", grid)) grid.innerHTML = `<div class="empty-state"><span class="empty-icon">${icon("camera")}</span><h3>Your workspace is ready.</h3><p>Add your first webcam, IP stream, or recorded video to start detecting and recognizing faces.</p><button class="button secondary" data-action="add-camera">${icon("plus")}Connect your first camera</button></div>`;
      continue;
    }
    $(".empty-state", grid)?.remove();
    for (const camera of cameras) {
      let card = map.get(camera.id);
      if (!card) {
        card = document.createElement("article");
        card.className = "camera-card";
        card.dataset.camera = camera.id;
        card.dataset.grid = id;
        card._previewGeneration = 0;
        card.innerHTML = `<div class="camera-preview"><div class="camera-media" hidden><img alt="" hidden><svg class="camera-overlay" aria-hidden="true" hidden></svg></div><div class="preview-empty">${icon("camera")}<strong></strong><span></span></div><span class="camera-status"><i class="status-dot"></i><span></span></span><span class="preview-fps" hidden></span><div class="camera-fullscreen-caption"><strong class="camera-fullscreen-name"></strong><span class="camera-fullscreen-help"></span></div><button type="button" class="camera-fullscreen-button" data-action="fullscreen-camera"></button></div><div class="camera-meta"><div class="camera-title-row"><h3 class="camera-title"></h3><button class="icon-button" data-action="edit-camera" aria-label="Edit camera">${icon("edit")}</button></div><p class="camera-location"></p><div class="camera-detail-row"><span class="camera-source"></span><div class="camera-controls"><button class="button small secondary camera-toggle"></button><button type="button" class="button small secondary" data-action="ptz-camera">PTZ</button><button type="button" class="button small secondary" data-zone-editor="${escapeHTML(camera.id)}">Zones</button><button class="icon-button danger" data-action="delete-camera" aria-label="Remove camera">${icon("trash")}</button></div></div></div><div class="camera-decisions" hidden></div><div class="camera-source-notice" hidden></div><div class="camera-error" hidden></div>`;
        const image = $("img", card);
        image.addEventListener("load", () => finishPreview(card, image));
        image.addEventListener("error", () => {
          if (!card._pendingPreview || image.getAttribute("src") !== card._pendingPreview.url) return;
          clearCardPreview(card);
          $(".preview-empty", card).hidden = false;
        });
        map.set(camera.id, card);
        grid.append(card);
      }
      const running = isRunning(camera);
      const finishedVideo = camera.source_type === "video" && camera.status === "ended" && camera.frames > 0;
      const nextEpoch = String(camera.stream_epoch ?? "0");
      const visible = id === (app.view === "overview" ? "overview-camera-grid" : app.view === "cameras" ? "camera-grid" : "");
      const previewActive = visible && app.connected && (camera.status === "running" || finishedVideo);
      if ((card.dataset.epoch !== undefined && card.dataset.epoch !== nextEpoch)
        || !previewActive || card.dataset.previewActive !== String(previewActive)) clearCardPreview(card);
      if (card.dataset.previewState !== camera.status) card._finishedPreviewFetched = false;
      card.dataset.previewState = camera.status;
      card.dataset.previewActive = String(previewActive);
      card.dataset.running = String(running);
      card.dataset.epoch = nextEpoch;
      $(".camera-title", card).textContent = camera.name;
      updateCameraFullscreenButton(card, cameraFullscreen?.card === card);
      $(".camera-location", card).textContent = camera.location || "No location added";
      $("img", card).alt = `${finishedVideo ? "Processed video frame" : "Live preview"} from ${camera.name}`;
      $(".camera-source", card).textContent = camera.source_name || (camera.source_type === "ip_camera" ? "IP STREAM" : String(camera.source_type || "source").toUpperCase());
      const status = $(".camera-status", card);
      status.className = `camera-status ${camera.status || "stopped"}`;
      $("span", status).textContent = finishedVideo ? "finished" : camera.status || "stopped";
      const empty = $(".preview-empty", card);
      const initialization = camera.status === "starting" ? modelInitializationInfo() : null;
      $("strong", empty).textContent = initialization ? initialization.label : camera.status === "stopping" ? "Stopping camera"
        : camera.status === "reconnecting" ? "Reconnecting camera" : running ? "Waiting for a frame"
          : camera.status === "error" ? "Stream needs attention" : finishedVideo ? "Video finished" : "Camera is stopped";
      $("span", empty).textContent = initialization ? `${initialization.summary} · Stop to cancel`
        : camera.status === "stopping" ? "Closing the camera worker…" : running ? card._previewError || "Connecting to your source…" : finishedVideo ? "Replay to process this recording again." : "";
      if (!running && !finishedVideo) { $("img", card).hidden = true; empty.hidden = false; }
      const rate = $(".preview-fps", card);
      rate.hidden = (!running && !finishedVideo) || !camera.frames;
      rate.textContent = finishedVideo ? `${number(camera.frames)} frames processed` : `${number(camera.preview_fps, 1)} preview FPS · ${number(camera.inference_fps ?? camera.fps, 1)} AI FPS`;
      const toggle = $(".camera-toggle", card);
      toggle.dataset.action = running ? "stop-camera" : "start-camera";
      toggle.disabled = !running && camera.enabled === false;
      toggle.title = camera.enabled === false ? "Enable this camera in Edit camera to start it." : "";
      toggle.innerHTML = `${icon(running ? "stop" : "play")}${running ? "Stop" : camera.enabled === false ? "Disabled" : finishedVideo ? "Replay" : "Start"}`;
      $(".camera-source-notice", card).hidden = !camera.source_notice;
      $(".camera-source-notice", card).textContent = camera.source_notice || "";
      $(".camera-error", card).hidden = !camera.error;
      $(".camera-error", card).textContent = camera.error || "";
      const decisions = $(".camera-decisions", card);
      decisions.hidden = !(camera.faces || []).length;
      decisions.innerHTML = (camera.faces || []).map(faceDecisionBadge).join("");
    }
  }
}

function previewRefreshDelay() {
  const rate = Number(app.settings?.runtime?.preview_fps || 20);
  return Math.ceil(1000 / Math.max(1, Math.min(30, rate)));
}

function schedulePreviewRefresh() {
  refreshPreviews();
  setTimeout(schedulePreviewRefresh, previewRefreshDelay());
}

function refreshPreviews() {
  if (document.hidden || !app.connected || !["overview", "cameras"].includes(app.view)) return;
  const grid = app.view === "overview" ? $("#overview-camera-grid") : $("#camera-grid");
  const limit = Number(app.settings?.runtime?.preview_fps || 20);
  const now = Date.now();
  for (const card of $$(".camera-card", grid)) {
    if (card.dataset.previewActive !== "true" || card._finishedPreviewFetched || now < Number(card._previewRetryAt || 0)) continue;
    const image = $("img", card);
    if (image.dataset.loading === "true" || now - Number(image.dataset.lastRequest || 0) < 1000 / Math.max(1, limit)) continue;
    image.dataset.loading = "true";
    image.dataset.lastRequest = String(now);
    const request = {generation: card._previewGeneration, epoch: card.dataset.epoch, final: card.dataset.previewState === "ended", controller: new AbortController(), url: null, metadata: null};
    card._previewRequest = request;
    requestWithDeadline(`/api/cameras/${encodeURIComponent(card.dataset.camera)}/frame.jpg?t=${now}`, {signal: request.controller.signal, cache: "no-store"}, async (response) => {
        if (!response.ok) throw new Error("Preview unavailable");
        request.metadata = window.previewOverlays?.decodeHeader(response.headers.get("X-Frame-Metadata"), response.headers.get("X-Frame-Token")) || null;
        const blob = await response.blob();
        if (!previewRequestIsCurrent(card, request) || card._previewRequest !== request) return;
        if (request.metadata && (String(request.metadata.epoch) !== request.epoch
          || !window.previewOverlays.isNewer(request.metadata, card._overlayMetadata))) {
          card._previewRequest = null;
          image.dataset.loading = "";
          if (request.final && card._previewURL && String(request.metadata.epoch) === request.epoch) card._finishedPreviewFetched = true;
          return;
        }
        request.url = URL.createObjectURL(blob);
        card._pendingPreview = request;
        request.decodeTimer = setTimeout(() => {
          if (card._previewRequest !== request) return;
          clearCardPreview(card);
          card._previewError = "Preview timed out. Retrying…";
          card._previewRetryAt = Date.now() + 1000;
          const detail = $("span", $(".preview-empty", card));
          if (detail) detail.textContent = card._previewError;
        }, 3000);
        image.src = request.url;
      }, 3000)
      .catch(() => {
        if (card._previewRequest !== request) return;
        clearCardPreview(card);
        card._previewError = "Preview unavailable. Retrying…";
        card._previewRetryAt = Date.now() + 1000;
        $(".preview-empty", card).hidden = false;
        const detail = $("span", $(".preview-empty", card));
        if (detail) detail.textContent = card._previewError;
      });
  }
}

function renderPeople() {
  const query = $("#people-search").value.trim().toLowerCase();
  const people = app.people.filter((person) => `${person.identity} ${person.student_id || ""} ${person.name || ""} ${person.role || ""} ${person.lab_session || ""}`.toLowerCase().includes(query));
  $("#people-count").textContent = app.peopleError ? "Gallery unavailable" : `${app.people.length} registered ${app.people.length === 1 ? "person" : "people"}`;
  const grid = $("#people-grid");
  const key = JSON.stringify([query, app.people, app.peopleError]);
  if (grid.dataset.renderKey === key) return;
  grid.dataset.renderKey = key;
  if (app.peopleError) {
    grid.innerHTML = `<div class="empty-state"><span class="empty-icon">${icon("info")}</span><h3>Your gallery needs attention.</h3><p>${escapeHTML(app.peopleError)}</p><button class="button secondary" data-view="performance">Review model and gallery settings${icon("arrow")}</button></div>`;
    return;
  }
  if (!people.length) {
    grid.innerHTML = `<div class="empty-state"><span class="empty-icon">${icon("people")}</span><h3>${query ? "No matching identities" : "Make your first introduction."}</h3><p>${query ? "Try a different name or student ID." : "Create a local identity gallery with clear reference images. Recognition begins with a good introduction."}</p>${query ? "" : `<button class="button secondary" data-action="enroll">${icon("plus")}Enroll your first person</button>`}</div>`;
    return;
  }
  grid.innerHTML = people.map((person) => `<article class="person-card"><div class="person-avatar">${escapeHTML(initials(person.name || person.identity))}</div><h3>${escapeHTML(person.name || person.identity)}</h3><p>${escapeHTML(person.student_id || person.identity)} · ${escapeHTML(person.role || "Student")}</p><p>${escapeHTML(person.lab_session || "No session assigned")}</p><p>${number(person.samples)} reference ${person.samples === 1 ? "sample" : "samples"} · ${person.enrollment_ready === false ? "Needs enrollment" : "Enrolled"}</p><span class="person-tag${person.access_enabled === false ? " revoked" : ""}">${person.access_enabled === false ? "ACCESS REVOKED" : "ACCESS ENABLED"}</span><div class="person-actions"><button class="button small secondary" data-action="edit-person" data-identity="${escapeHTML(person.identity)}">Edit</button><button class="button small secondary" data-action="enroll-person" data-identity="${escapeHTML(person.identity)}">Add references</button><button class="button small secondary" data-action="toggle-person-access" data-identity="${escapeHTML(person.identity)}">${person.access_enabled === false ? "Restore access" : "Revoke access"}</button><button class="button small danger" data-action="delete-person" data-identity="${escapeHTML(person.identity)}">Remove</button></div></article>`).join("");
}

async function refreshClasses() {
  try {
    const [classes, audit] = await Promise.all([api("/api/classes"), api("/api/registration-audit")]);
    $("#class-access-list").innerHTML = (classes.classes || []).length ? classes.classes.map((row) => `<div class="class-access-row"><span><strong>${escapeHTML(row.lab_session)}</strong><small>${number(row.people_count)} registered · ${row.access_enabled ? "Access enabled" : "Access revoked"}</small></span><button type="button" class="button small secondary" data-action="toggle-class-access" data-session="${escapeHTML(row.lab_session)}" data-enabled="${!row.access_enabled}">${row.access_enabled ? "Revoke class" : "Restore class"}</button></div>`).join("") : '<p class="field-help">Assign lab sessions to registered people to manage access for a whole class.</p>';
    $("#registration-audit-list").innerHTML = (audit.audit || []).length ? `<div class="table-scroll"><table class="event-table"><thead><tr><th>Time</th><th>Action</th><th>Registration / class</th></tr></thead><tbody>${audit.audit.map((row) => `<tr><td>${escapeHTML(eventTime(row.time || row.created_at))}</td><td>${escapeHTML(row.action)}</td><td>${escapeHTML(row.identity || row.details?.lab_session || row.lab_session || row.target || "—")}</td></tr>`).join("")}</tbody></table></div>` : '<p class="field-help">No registration changes recorded.</p>';
  } catch (error) { $("#class-access-list").textContent = `Could not load class access: ${error.message}`; }
}

function openPerson(person) {
  if (!person) return;
  app.editingPerson = person.identity;
  $("#person-student-id").value = person.student_id || person.identity;
  $("#person-name").value = person.name || person.identity;
  $("#person-role").value = person.role || "Student";
  $("#person-session").value = person.lab_session || "";
  $("#person-access").checked = person.access_enabled !== false;
  inlineError("#person-error", null);
  openDialog("#person-dialog");
}

async function savePerson(event) {
  event.preventDefault();
  const button = $("#person-save");
  button.disabled = true;
  try {
    await api(`/api/people/${encodeURIComponent(app.editingPerson)}`, {method: "PUT", body: JSON.stringify({student_id: $("#person-student-id").value.trim(), name: $("#person-name").value.trim(), role: $("#person-role").value, lab_session: $("#person-session").value.trim(), access_enabled: $("#person-access").checked})});
    $("#person-dialog").close();
    toast("Registration and permissions updated.");
    await refresh(); await refreshClasses();
  } catch (error) { inlineError("#person-error", error); }
  finally { button.disabled = false; }
}

function decisionStatus(face) {
  if (face.access_allowed === false) return "UNAUTHORIZED";
  if (face.tracking_kind === "body" && typeof face.face_locked === "boolean") {
    return face.face_locked && face.recognition_status === "RECOGNIZED" ? "AUTHORIZED" : "UNAUTHORIZED";
  }
  if (face.appearance_pending === true) return "PENDING";
  const status = String(face.status || "").toUpperCase();
  return ["PENDING", "AUTHORIZED", "UNAUTHORIZED"].includes(status)
    ? status : face.identity ? "AUTHORIZED" : "PENDING";
}
function faceDecisionBadge(face) {
  const status = decisionStatus(face);
  if (face.tracking_kind === "body" && typeof face.face_locked === "boolean") {
    const locked = face.face_locked && face.recognition_status === "RECOGNIZED";
    const name = locked ? (face.display_name || face.name || face.identity || "Recognized") : "Unknown";
    const text = `${name}${face.access_allowed === false ? " · Access denied" : ""}`;
    return `<span class="review-badge ${status.toLowerCase()}">${escapeHTML(text)}</span>`;
  }
  const pending = face.appearance_pending === true ? "Appearance match · face needed"
    : face.tracking_kind === "body" && face.face_visible === false ? "Face needed" : "Verifying";
  const tracking = face.tracking_kind === "body" ? "Verified · body tracking" : "Verified · tracking";
  const text = status === "AUTHORIZED" ? `${face.display_name || face.identity || "Confirmed identity"} · ${face.recognition_locked ? tracking : "Recognized"}`
    : status === "UNAUTHORIZED" ? (face.access_allowed === false ? "Access denied" : "Unrecognized · review") : pending;
  return `<span class="review-badge ${status.toLowerCase()}">${status === "AUTHORIZED" && face.recognition_locked ? icon("shield") : ""}${escapeHTML(text)}</span>`;
}
function eventKind(event) {
  return ["authorized", "recognized"].includes(event.type) ? "known"
    : ["unauthorized", "unknown", "access_denied", "restricted_zone", "after_hours_intrusion"].includes(event.type) ? "unknown"
      : event.type === "pending" ? "pending" : "system";
}
function eventTitle(event) {
  const kind = eventKind(event);
  const incident = {access_denied: "Access denied · review", restricted_zone: "Restricted zone · review", after_hours_intrusion: "After-hours human · review"}[event.event_type || event.type];
  if (incident) return incident;
  return kind === "known" ? event.identity || "Authorized person"
    : kind === "unknown" ? "Unrecognized · review"
      : kind === "pending" ? "Verifying face" : event.message || "System event";
}
function eventTime(value, compact = false) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "—" : compact
    ? date.toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"})
    : date.toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit"});
}
function eventAvatar(event) {
  const kind = eventKind(event);
  return `<span class="event-avatar ${kind}">${kind === "known" ? escapeHTML(initials(event.identity)) : icon(kind === "unknown" ? "people" : kind === "pending" ? "clock" : "activity")}</span>`;
}
function renderEvents() {
  const events = activityEvents();
  $("#recent-events").innerHTML = events.length ? events.slice(0, 6).map((event) =>
    `<div class="recent-event">${eventAvatar(event)}<div class="event-content"><span class="event-name" title="${escapeHTML(eventTitle(event))}">${escapeHTML(eventTitle(event))}</span><p class="event-camera">${escapeHTML(event.camera_name || "Workspace")}${event.track_id != null ? ` · track ${escapeHTML(event.track_id)}` : ""}</p></div><time class="event-time">${eventTime(event.time, true)}</time></div>`
  ).join("") : `<div class="mini-empty"><span class="empty-icon">${icon("activity")}</span>No activity yet.<br>Start a camera to see observations here.</div>`;
  const filtered = events.filter((event) => app.eventFilter === "all" || eventKind(event) === app.eventFilter);
  $("#event-count").textContent = `${filtered.length} ${filtered.length === 1 ? "event" : "events"}`;
  $("#events-table-body").innerHTML = filtered.length ? filtered.slice(0, 500).map((event) => {
    const kind = eventKind(event);
    return `<tr><td><div class="table-person">${eventAvatar(event)}<span>${escapeHTML(eventTitle(event))}${event.track_id != null ? `<small>Track ${escapeHTML(event.track_id)}</small>` : ""}</span></div></td><td>${escapeHTML(event.camera_name || "Workspace")}</td><td><time>${eventTime(event.time)}</time></td><td>${event.similarity == null ? "—" : number(event.similarity, 3)}</td><td><span class="event-status ${kind}">${isSessionEntry(event) ? "ENTERED" : kind === "known" ? "Authorized" : kind === "unknown" ? "Needs review" : kind === "pending" ? "Verifying" : "System"}</span></td></tr>`;
  }).join("") : `<tr><td class="table-empty" colspan="5">${app.eventFilter === "all" ? "No observations yet. Start a camera to begin your session." : "No events match this filter."}</td></tr>`;
}

async function refreshRecords() {
  const view = app.view;
  if (document.hidden || !["attendance", "alerts"].includes(view) || app.recordsLoading) return;
  app.recordsLoading = true;
  try {
    const requestPath = view === "alerts" ? incidentPath() : `/api/${view}`;
    const result = await api(requestPath);
    if (view === "alerts" && requestPath !== incidentPath()) return;
    if (view === "attendance") {
      app.attendance = Array.isArray(result.attendance) ? result.attendance : [];
      app.attendanceLoaded = true;
      app.attendanceError = "";
    } else {
      app.alerts = Array.isArray(result.alerts) ? result.alerts : [];
      app.alertStatus = result.status || {};
      app.alertsLoaded = true;
      app.alertsError = "";
    }
  } catch (error) {
    if (view === "attendance") app.attendanceError = error.message;
    else app.alertsError = error.message;
  } finally {
    app.recordsLoading = false;
    if (app.view === view) {
      if (view === "attendance") renderAttendance();
      else renderAlerts();
    }
  }
}

function renderAttendance() {
  if (app.view !== "attendance") return;
  const query = $("#attendance-search").value.trim().toLowerCase();
  const day = $("#attendance-day").value;
  const rows = [...app.attendance].sort((a, b) => new Date(b.time) - new Date(a.time));
  const filtered = rows.filter((row) => (!day || row.day === day)
    && `${row.identity || ""} ${row.profile?.name || ""} ${row.profile?.student_id || ""} ${row.profile?.lab_session || ""} ${row.camera_name || ""}`.toLowerCase().includes(query));
  const visible = filtered.slice(0, 1000);
  $("#attendance-total").textContent = app.attendanceLoaded ? number(rows.length) : "—";
  $("#attendance-people").textContent = app.attendanceLoaded ? number(new Set(rows.map((row) => row.identity)).size) : "—";
  $("#attendance-visible").textContent = app.attendanceLoaded ? number(filtered.length) : "—";
  $("#attendance-count").textContent = `${number(visible.length)} shown · ${number(filtered.length)} matching records`;
  inlineError("#attendance-error", app.attendanceError);
  $("#attendance-table-body").innerHTML = visible.length ? visible.map((row) =>
    `<tr><td><div class="table-person"><span class="event-avatar known">${escapeHTML(initials(row.identity))}</span><span>${escapeHTML(row.profile?.name || row.identity)}<small>${escapeHTML(row.profile?.student_id || row.identity)} · ${escapeHTML(row.profile?.role || "Student")} · ${escapeHTML(row.profile?.lab_session || "No session")} · Track ${escapeHTML(row.track_id ?? "—")}</small></span></div></td><td>${escapeHTML(row.day || "—")}</td><td>${escapeHTML(row.camera_name || "—")}</td><td><time>${eventTime(row.time)}</time></td><td>${row.similarity == null ? "—" : number(row.similarity, 3)}</td></tr>`
  ).join("") : `<tr><td class="table-empty" colspan="5">${app.attendanceError ? "Saved attendance could not be loaded. See the error above." : !app.attendanceLoaded ? "Loading saved attendance…" : query || day ? "No records match these filters." : "No attendance yet. Enroll students in People, then start a camera. Confirmed identities appear here."}</td></tr>`;
}

function reviewAlerts() {
  return app.alerts.filter((row) => ["UNAUTHORIZED", "UNIDENTIFIED"].includes(row.status));
}

function incidentPath() {
  const query = app.alertQuery || {};
  const parts = Object.entries(query).filter(([, value]) => value).map(([key, value]) => `${key}=${encodeURIComponent(value)}`);
  return `/api/alerts${parts.length ? `?${parts.join("&")}` : ""}`;
}

function alertDelivery(row) {
  const provider = app.alertStatus?.delivery_mode === "telegram" ? "Telegram" : "Webhook";
  const labels = {
    not_configured: `${provider} not configured`, disabled: `${provider} delivery disabled`,
    queued: `Queued for ${provider.toLowerCase()}`, pending: `Queued for ${provider.toLowerCase()}`, sent: `${provider} delivered`,
    delivered: `${provider} delivered`, failed: `${provider} delivery failed`,
    dashboard: "Saved in this dashboard", dashboard_only: "Saved in this dashboard", skipped: "Saved in this dashboard",
  };
  return labels[row.delivery_status] || (app.alertStatus?.delivery_configured || app.alertStatus?.webhook_configured || app.alertStatus?.telegram_configured
    ? String(row.delivery_status || "Saved locally") : `${provider} not configured`);
}

function renderWebhookStatus() {
  const panel = $("#alert-delivery-status");
  const status = app.alertStatus;
  const supervision = app.settings?.app?.supervision || {};
  const urlEnv = supervision.webhook_url_env || "CHOKEPOINT_ALERT_WEBHOOK_URL";
  const tokenEnv = supervision.webhook_token_env || "CHOKEPOINT_ALERT_WEBHOOK_TOKEN";
  let heading = "Loading webhook status";
  let message = "Delivery availability appears when this view connects to the server.";
  let warning = false;
  if (status) {
    if (supervision.enabled === false) {
      heading = "Attendance and review recording are paused";
      message = "Saved records remain available. Enable attendance and review recording in Performance to create new records.";
    } else if (status.delivery_mode === "dashboard") {
      heading = "Dashboard review only";
      message = "Reviews are saved locally. Select Telegram + dashboard or Webhook + dashboard in Performance to forward them.";
    } else if (status.delivery_mode === "telegram") {
      heading = status.telegram_configured ? "Telegram destination configured" : "Telegram not configured";
      warning = !status.telegram_configured;
      message = status.telegram_configured
        ? "Incidents queue the face, person view and full CCTV frame for the configured supervisor chat. Check each delivery status."
        : `Set <code>${escapeHTML(supervision.telegram_bot_token_env || "CHOKEPOINT_TELEGRAM_BOT_TOKEN")}</code> and <code>${escapeHTML(supervision.telegram_chat_id_env || "CHOKEPOINT_TELEGRAM_CHAT_ID")}</code> in the server environment, then restart. Tokens and chat IDs stay on the server. See docs/LAB_MODULES.md.`;
    } else if (status.webhook_configured) {
      heading = "Webhook destination configured";
      message = "Check each review's delivery status. Acknowledging a review updates its local record.";
    } else {
      heading = "Webhook not configured";
      message = `Reviews are saved in this dashboard. Set <code>${escapeHTML(urlEnv)}</code> on the server before starting it. If the endpoint needs a token, use <code>${escapeHTML(tokenEnv)}</code>. Endpoint URLs and tokens stay in environment variables.`;
      warning = true;
    }
  }
  panel.className = `delivery-notice panel${warning ? " warning" : ""}`;
  panel.innerHTML = `${icon("shield")}<div><strong>${heading}</strong>${message}</div>`;
}

function renderAlerts() {
  if (app.view !== "alerts") return;
  const all = reviewAlerts();
  const open = all.filter((row) => !row.acknowledged);
  const filtered = all.filter((row) => app.alertFilter === "all"
    || (app.alertFilter === "acknowledged" ? row.acknowledged : !row.acknowledged))
    .sort((a, b) => new Date(b.time) - new Date(a.time));
  const visible = filtered.slice(0, 200);
  $("#alerts-open").textContent = app.alertsLoaded ? number(open.length) : "—";
  $("#alerts-acknowledged").textContent = app.alertsLoaded ? number(all.length - open.length) : "—";
  $("#alerts-queued").textContent = app.alertStatus ? number(app.alertStatus.delivery_mode === "dashboard" ? 0 : app.alertStatus.delivery_pending ?? app.alertStatus.queued ?? 0) : "—";
  $("#alerts-count").textContent = `${number(visible.length)} shown · ${number(filtered.length)} matching reviews`;
  inlineError("#alerts-error", app.alertsError);
  renderWebhookStatus();
  const grid = $("#alerts-list");
  const key = JSON.stringify([visible, app.alertFilter, app.alertsError, app.alertsLoaded]);
  if (grid.dataset.renderKey === key) return;
  grid.dataset.renderKey = key;
  if (!visible.length) {
    grid.innerHTML = `<div class="empty-state"><span class="empty-icon">${icon("shield")}</span><h3>${app.alertsError ? "Reviews are unavailable." : !app.alertsLoaded ? "Loading saved reviews…" : "No reviews in this view."}</h3><p>${app.alertsError ? "See the error above and try this view again." : "Enroll students in People first. Faces still being verified stay pending; unrecognized decisions appear here for a person's review."}</p></div>`;
    return;
  }
  grid.innerHTML = visible.map((row) => {
    const incidentTitle = {after_hours_intrusion: "After-hours human · review", restricted_zone: "Restricted zone · review", access_denied: "Access denied · review"}[row.event_type] || "Unrecognized · review";
    const imageBase = `/api/alerts/${encodeURIComponent(String(row.id))}/image.jpg`;
    const originals = (row.available_image_kinds || []).filter((kind) => ["face", "frame"].includes(kind)).map((kind) => `<a class="button small secondary" href="${imageBase}?kind=${kind}" target="_blank" rel="noopener">${kind === "face" ? "Face snapshot" : "Full CCTV frame"}</a>`).join("");
    const enlargedKind = (row.available_image_kinds || []).includes("face") ? "face" : row.image_kind === "person_context" ? "person_context" : "face";
    const mediaLinks = originals + (row.image_available ? `<a class="button small secondary" href="${imageBase}?kind=${enlargedKind}&amp;scale=2" target="_blank" rel="noopener">Enlarge ${enlargedKind === "face" ? "face" : "view"} (up to 2×)</a><small class="muted">For manual review. Original retained; enlargement does not verify identity.</small>` : "");
    const imageURL = `/api/alerts/${encodeURIComponent(String(row.id))}/image.jpg`;
    const personView = row.image_kind === "person_context";
    const imageLabel = personView ? "Person view" : "Face crop";
    const imageAlt = personView ? "Visible person for manual review" : "Face crop for manual review";
    return `<article class="alert-card panel${personView ? " person-context" : ""}"><div class="alert-visual"><div class="alert-image${personView ? " person-context" : ""}">${row.image_available ? `<img data-alert-image src="${escapeHTML(imageURL)}" alt="${imageAlt}" loading="lazy" decoding="async">` : ""}<span class="alert-image-placeholder"${row.image_available ? " hidden" : ""}>${icon("camera")}<span>Image unavailable</span></span></div><p class="alert-image-kind">${imageLabel}</p></div><div class="alert-content"><span class="review-badge ${row.acknowledged ? "acknowledged" : "unauthorized"}">${row.acknowledged ? "Acknowledged" : "Needs review"}</span><h2>${escapeHTML(incidentTitle)}</h2><p class="alert-meta">${escapeHTML(row.camera_name || "Camera")} · track ${escapeHTML(row.track_id ?? "—")}<br><time>${eventTime(row.time)}</time></p><p class="alert-context">${escapeHTML(row.zone_name || row.reason || "")}</p><div class="alert-media-links">${mediaLinks}</div><div class="alert-facts"><span>Similarity ${row.similarity == null ? "—" : number(row.similarity, 3)}</span><span>${number(row.samples)} accepted samples</span></div><p class="alert-delivery${row.delivery_status === "failed" ? " failed" : ""}">${escapeHTML(alertDelivery(row))}</p>${row.acknowledged ? `<span class="muted">Review acknowledged</span>` : `<button class="button secondary" data-action="acknowledge-alert" data-alert-id="${escapeHTML(row.id)}">${icon("check")}Acknowledge review</button>`}</div></article>`;
  }).join("");
  $$(".alert-card", grid).forEach((card) => {
    const image = $("img", card);
    if (image) image.addEventListener("error", () => {
      image.hidden = true;
      $(".alert-image-placeholder", card).hidden = false;
    }, {once: true});
  });
}

async function acknowledgeAlert(id, button) {
  button.disabled = true;
  try {
    await api(`/api/alerts/${encodeURIComponent(String(id))}/acknowledge`, {method: "POST"});
    toast("Review marked as acknowledged.");
    await refreshRecords();
  } catch (error) {
    app.alertsError = error.message;
    if (app.view === "alerts") renderAlerts();
    toast(error.message, true);
  } finally { button.disabled = false; }
}

function updateSourceForm() {
  const type = $("#camera-source-type").value;
  const input = $("#camera-source");
  const upload = type === "video" && $("#camera-video-mode").value !== "path";
  const fileInput = $("#camera-video-file");
  const keepSource = app.editingCamera && type === app.editingCamera.source_type;
  const labels = {ip_camera: "Camera address or stream URL", rtsp: "Stream URL", webcam: "Webcam index", video: "Video file path"};
  $("#camera-source-label").firstChild.textContent = labels[type];
  $("#camera-source-label").hidden = upload;
  input.disabled = upload;
  input.type = type === "webcam" ? "number" : "text";
  input.min = "0";
  input.step = "1";
  input.required = !keepSource && !upload;
  input.placeholder = keepSource ? "Leave blank to keep saved source" : ["rtsp", "ip_camera"].includes(type) ? "rtsp://camera-ip:554/stream" : type === "webcam" ? "0" : "C:\\Videos\\entrance.mp4";
  $("#camera-video-options").hidden = type !== "video";
  $("#camera-video-upload").hidden = !upload;
  fileInput.disabled = !upload;
  fileInput.required = upload && !keepSource;
  const file = fileInput.files?.[0];
  $("#camera-video-selected").textContent = file ? `${file.name} · ${number(file.size / (1024 * 1024), 1)} MB`
    : keepSource && type === "video" ? `Saved video: ${app.editingCamera.source_masked || "recording"}. Choose a file only to replace it.` : "No video selected.";
  $("#camera-source-help").textContent = type === "webcam" ? "Choose a device name reported by this computer, or enter its camera index manually."
    : type === "video" ? upload ? "Choose a recording, save it, then Start to track bodies and faces. Processed locally on this computer."
      : "Enter an absolute video file path on this computer, then save and Start to process it."
      : type === "ip_camera" ? "Paste the camera address or a full RTSP/MJPEG stream URL. For the IP Webcam phone app, its /video endpoint is detected automatically when you start the camera. Credentials are hidden after saving."
        : "Use a stream address reachable from this machine. Credentials are hidden after saving.";
  if (keepSource && !upload) $("#camera-source-help").textContent = `Saved source: ${app.editingCamera.source_masked || "hidden"}. Leave the field blank to keep it, or enter a replacement.`;
  const chooser = $("#camera-device-label");
  if (chooser) chooser.hidden = type !== "webcam";
  if (type === "webcam") loadCameraDevices();
}

async function loadCameraDevices() {
  let label = $("#camera-device-label");
  if (!label) {
    label = document.createElement("label");
    label.id = "camera-device-label";
    label.textContent = "Available local cameras";
    const select = document.createElement("select");
    select.id = "camera-device";
    select.setAttribute("aria-label", "Available local cameras");
    select.addEventListener("change", () => {
      if (select.value === "") return;
      $("#camera-source").value = select.value;
      const name = $("#camera-form").elements.name;
      if (!name.value.trim()) name.value = select.selectedOptions[0].dataset.deviceName || "";
    });
    label.appendChild(select);
    $("#camera-source-label").after(label);
  }
  const select = $("#camera-device");
  label.hidden = false;
  select.innerHTML = '<option value="">Loading camera names…</option>';
  select.disabled = true;
  try {
    const response = await api("/api/camera-devices?refresh=true");
    select.innerHTML = '<option value="">Choose a camera, or enter its index</option>';
    for (const device of response.devices || []) {
      const option = document.createElement("option");
      option.value = device.source;
      option.dataset.deviceName = device.name;
      option.textContent = `${device.name} (device ${device.index})`;
      select.appendChild(option);
    }
    select.disabled = !response.devices?.length;
    if (select.disabled) select.options[0].textContent = "No named cameras found — enter an index";
    else select.value = $("#camera-source").value;
  } catch {
    select.innerHTML = '<option value="">Names unavailable — enter a camera index</option>';
  }
  label.hidden = $("#camera-source-type").value !== "webcam";
}

function renderROI() {
  const enabled = $("#roi-enabled").checked;
  const [left, top, right, bottom] = ["left", "top", "right", "bottom"].map((key) => Number($(`#roi-${key}`).value));
  for (const key of ["left", "top", "right", "bottom"]) $(`#roi-${key}`).disabled = !enabled;
  const selection = $("#roi-selection");
  selection.style.left = `${enabled ? left * 100 : 0}%`;
  selection.style.top = `${enabled ? top * 100 : 0}%`;
  selection.style.width = `${enabled ? Math.max(0, right - left) * 100 : 100}%`;
  selection.style.height = `${enabled ? Math.max(0, bottom - top) * 100 : 100}%`;
  $("span", selection).textContent = enabled ? "RECOGNITION ROI" : "FULL FRAME";
}

function ptzPath(cameraID) { return `/api/cameras/${encodeURIComponent(cameraID)}/ptz`; }
const trackingFields = [
  ["pan", "pan_step_degrees", 10, 1], ["tilt", "tilt_step_degrees", 5, 1],
  ["deadzone", "deadzone_fraction", 0.4, 100], ["cooldown", "cooldown_seconds", 0.5, 1],
  ["settle", "settle_seconds", 0.4, 1], ["home", "idle_home_seconds", 8, 1],
  ["scan", "max_follow_seconds", 5, 1], ["dwell", "home_dwell_seconds", 5, 1],
];
function trackingCycleStatus(status) {
  if (status.scan_phase === "returning_home") return "Scan complete. Returning to the starting position before following again.";
  if (status.scan_phase === "home_dwell") {
    const remaining = Number(status.home_dwell_remaining_seconds);
    return `Watching the chokepoint${Number.isFinite(remaining) ? ` for ${Math.max(0, Math.ceil(remaining))} more seconds` : ""} before another scan.`;
  }
  return "";
}
function syncTrackingControls() {
  const ready = Boolean(app.trackingLoaded) && !app.trackingBusy;
  for (const [id] of trackingFields) $(`#tracking-${id}`).disabled = !ready;
  for (const id of ["auto", "save", "manual"]) $(`#tracking-${id}`).disabled = !ready;
  $("#tracking-camera").disabled = Boolean(app.trackingBusy);
}
function showTrackingStatus(status = {}) {
  $("#tracking-mode-label").textContent = status.auto_tracking ? "ON" : "OFF";
  const modes = {
    waiting: "Waiting for an unrecognized person outside the center deadzone.",
    follow_face: "Following an unrecognized face.", follow_body: "Following the upper body while the face is hidden.",
    searching: "Briefly searching near the edge where the target left view.",
    home: "Returning to the camera's starting position.", manual: "Paused briefly for manual movement.",
    disabled: "Automatic tracking is off.",
  };
  const camera = (app.state.cameras || []).find(item => item.id === app.trackingCameraID);
  const cycle = trackingCycleStatus(status);
  $("#tracking-live-status").textContent = status.error
    ? status.scan_phase === "returning_home" ? "Return not confirmed. Automatic following is paused while the camera retries returning to start."
      : ["home", "capture_home"].includes(status.last_command)
      ? "Could not confirm the starting position. Check the connection, or relaunch the dashboard to capture a new home position."
      : "Camera control connection failed. Check the camera network and account in camera setup."
    : camera && !isRunning(camera) ? "Start this camera in Cameras to use automatic tracking."
      : cycle || (status.moving ? "Camera moving or stabilizing."
        : modes[status.tracking?.mode] || (status.auto_tracking ? "Auto-tracking enabled." : "Automatic tracking is off."));
  $("#tracking-home-status").textContent = status.home_source === "startup"
    ? status.home_ready ? "Home: the original position saved at the first start in this dashboard run."
      : "Home: waiting to capture the camera's starting position."
    : "Home is captured before the first camera movement in this dashboard run.";
}
function renderTrackingCameras() {
  const cameras = (app.state.cameras || []).filter(camera => ["rtsp", "ip_camera"].includes(camera.source_type));
  const select = $("#tracking-camera");
  const options = cameras.map(camera => `<option value="${escapeHTML(camera.id)}">${escapeHTML(camera.name)}</option>`).join("");
  if (select.innerHTML !== options) select.innerHTML = options;
  if (!cameras.some(camera => camera.id === app.trackingCameraID)) {
    const camera = cameras.find(isRunning) || cameras.find(camera => camera.source_type === "rtsp") || cameras[0];
    app.trackingCameraID = camera?.id || null;
    app.trackingLoaded = false;
    if (camera) loadTrackingSettings();
    else { $("#tracking-mode-label").textContent = "No IP camera"; syncTrackingControls(); }
  }
  if (app.trackingCameraID) select.value = app.trackingCameraID;
}
async function loadTrackingSettings() {
  const cameraID = app.trackingCameraID;
  const generation = app.trackingGeneration = (app.trackingGeneration || 0) + 1;
  app.trackingLoaded = false;
  app.trackingBusy = true;
  syncTrackingControls();
  inlineError("#tracking-error", null);
  if (!cameraID) { app.trackingBusy = false; syncTrackingControls(); return; }
  try {
    const result = await api(ptzPath(cameraID));
    if (cameraID !== app.trackingCameraID || generation !== app.trackingGeneration) return;
    app.trackingConfig = result.config || {};
    for (const [id, key, fallback, scale] of trackingFields) $(`#tracking-${id}`).value = String((app.trackingConfig[key] ?? fallback) * scale);
    $("#tracking-auto").checked = app.trackingConfig.auto_tracking === true;
    app.trackingLoaded = true;
    showTrackingStatus(result.status);
  } catch {
    if (cameraID === app.trackingCameraID && generation === app.trackingGeneration) inlineError("#tracking-error", "Could not load camera tracking settings. Reload settings to retry.");
  } finally {
    if (cameraID === app.trackingCameraID && generation === app.trackingGeneration) { app.trackingBusy = false; syncTrackingControls(); }
  }
}
async function refreshTrackingStatus() {
  if (!app.trackingLoaded || app.trackingBusy || app.trackingPolling) return;
  const cameraID = app.trackingCameraID, generation = app.trackingGeneration;
  app.trackingPolling = true;
  try {
    const result = await api(ptzPath(cameraID));
    if (cameraID !== app.trackingCameraID || generation !== app.trackingGeneration || app.trackingBusy) return;
    app.trackingConfig = result.config;
    $("#tracking-auto").checked = result.config.auto_tracking === true;
    showTrackingStatus(result.status);
  } catch { if (cameraID === app.trackingCameraID) $("#tracking-live-status").textContent = "Tracking status unavailable; reconnecting…"; }
  finally { app.trackingPolling = false; }
}
async function updateTrackingSettings(changes) {
  if (!app.trackingLoaded || app.trackingBusy) return;
  const cameraID = app.trackingCameraID;
  const generation = ++app.trackingGeneration;
  app.trackingBusy = true;
  syncTrackingControls();
  inlineError("#tracking-error", null);
  try {
    const result = await api(ptzPath(cameraID), {method: "PUT", body: JSON.stringify(changes)});
    if (cameraID !== app.trackingCameraID || generation !== app.trackingGeneration) return;
    app.trackingConfig = result.config;
    $("#tracking-auto").checked = result.config.auto_tracking === true;
    showTrackingStatus(result.status);
    toast("Camera tracking settings saved.");
  } catch {
    if (cameraID === app.trackingCameraID && generation === app.trackingGeneration) {
      $("#tracking-auto").checked = app.trackingConfig?.auto_tracking === true;
      inlineError("#tracking-error", "Could not save. Check the connection. For movement settings, turn auto-tracking off and wait for the camera to stop, then retry.");
    }
  } finally {
    if (cameraID === app.trackingCameraID && generation === app.trackingGeneration) { app.trackingBusy = false; syncTrackingControls(); }
  }
}
function toggleTracking() {
  const on = $("#tracking-auto").checked;
  return updateTrackingSettings(on ? {enabled: true, auto_tracking: true} : {auto_tracking: false});
}
function saveTrackingMovement(event) {
  event.preventDefault();
  const changes = {};
  for (const [id, key, , scale] of trackingFields) {
    const input = $(`#tracking-${id}`);
    if (!input.value.trim() || !Number.isFinite(Number(input.value))) { inlineError("#tracking-error", "Enter valid movement settings."); return; }
    changes[key] = Number(input.value) / scale;
  }
  return updateTrackingSettings(changes);
}
function ptzFormSettings() {
  const enabled = $("#ptz-enabled").checked;
  return {enabled, auto_tracking: enabled && $("#ptz-auto").checked,
    home_preset_id: $("#ptz-home-preset").value.trim()};
}
function syncPtzControls() {
  const ready = Boolean(app.ptzLoaded) && !app.ptzBusy;
  const dirty = !app.ptzSaved || JSON.stringify(ptzFormSettings()) !== JSON.stringify(app.ptzSaved);
  $("#ptz-enabled").disabled = !ready;
  $("#ptz-auto").disabled = !ready || !$("#ptz-enabled").checked;
  $("#ptz-home-preset").disabled = !ready;
  $("#ptz-save").disabled = !ready;
  $$("[data-ptz-command]").forEach((button) => {
    button.disabled = !ready || dirty || !app.ptzSaved.enabled;
  });
}
function showPtzStatus(status = {}) {
  const message = status.error ? ["home", "capture_home"].includes(status.last_command)
    ? "Starting position unavailable or return not confirmed. Check the connection or relaunch the dashboard to capture a new home."
    : "Connection needs attention. Check the camera and its saved account."
    : status.moving ? "Camera moving or stabilizing."
      : status.connected === true ? "Camera connected."
        : status.enabled ? "Camera connection has not been confirmed. Use Check connection."
          : "PTZ control is disabled.";
  const modes = {
    disabled: "Automatic tracking is off.", manual: "Automatic tracking is paused for manual control.",
    follow_face: "Following an unrecognized face toward the center.",
    follow_body: "Face hidden: following the person's upper body.",
    searching: "Person left view: briefly searching in the last known direction.",
    waiting: "Waiting for an unrecognized person.", home: "Returning to the camera's starting position.",
  };
  const mode = status.tracking?.mode;
  const detail = !status.error ? trackingCycleStatus(status) || (Object.hasOwn(modes, mode) ? modes[mode] : "") : "";
  $("#ptz-status").textContent = detail ? `${message} ${detail}` : message;
}
async function pollPtzStatus(cameraID, session) {
  if (app.ptzCameraID !== cameraID || app.ptzSession !== session) return;
  try {
    const result = await api(ptzPath(cameraID));
    if (app.ptzCameraID === cameraID && app.ptzSession === session) showPtzStatus(result?.status);
  } catch { /* Keep the last status and allow the next check to retry. */ }
  if (app.ptzCameraID === cameraID && app.ptzSession === session) {
    app.ptzStatusTimer = setTimeout(() => pollPtzStatus(cameraID, session), 2500);
  }
}
async function openPtz(camera) {
  if (!camera) return;
  const cameraID = camera.id;
  clearTimeout(app.ptzStatusTimer);
  const session = app.ptzSession = (app.ptzSession || 0) + 1;
  app.ptzCameraID = cameraID;
  app.ptzLoaded = false;
  app.ptzBusy = true;
  app.ptzSaved = null;
  $("#ptz-enabled").checked = false;
  $("#ptz-auto").checked = false;
  $("#ptz-home-preset").value = "1";
  $("#ptz-title").textContent = `PTZ controls · ${camera.name}`;
  $("#ptz-status").textContent = "Loading PTZ status…";
  inlineError("#ptz-error", null);
  syncPtzControls();
  openDialog("#ptz-dialog");
  try {
    const result = await api(ptzPath(cameraID));
    if (app.ptzCameraID !== cameraID || app.ptzSession !== session) return;
    const config = result?.config || {};
    $("#ptz-enabled").checked = config.enabled === true;
    $("#ptz-auto").checked = config.auto_tracking === true;
    $("#ptz-home-preset").value = String(config.home_preset_id || "1");
    app.ptzSaved = ptzFormSettings();
    app.ptzLoaded = true;
    showPtzStatus(result?.status);
    app.ptzStatusTimer = setTimeout(() => pollPtzStatus(cameraID, session), 2500);
  } catch {
    if (app.ptzCameraID === cameraID && app.ptzSession === session) inlineError("#ptz-error", "PTZ settings are unavailable. Check that the dashboard server is up to date.");
  } finally {
    if (app.ptzCameraID === cameraID && app.ptzSession === session) { app.ptzBusy = false; syncPtzControls(); }
  }
}
async function savePtz(event) {
  event.preventDefault();
  const cameraID = app.ptzCameraID;
  const session = app.ptzSession;
  if (!cameraID || !app.ptzLoaded || app.ptzBusy) return;
  const settings = ptzFormSettings();
  if (!settings.home_preset_id) { inlineError("#ptz-error", "Enter the doorway preset ID."); return; }
  app.ptzBusy = true;
  syncPtzControls();
  inlineError("#ptz-error", null);
  try {
    const result = await api(ptzPath(cameraID), {method: "PUT", body: JSON.stringify(settings)});
    if (app.ptzCameraID !== cameraID || app.ptzSession !== session) return;
    app.ptzSaved = settings;
    showPtzStatus(result?.status);
  } catch {
    if (app.ptzCameraID === cameraID && app.ptzSession === session) inlineError("#ptz-error", "Could not save PTZ settings. Check the camera configuration and try again.");
  } finally {
    if (app.ptzCameraID === cameraID && app.ptzSession === session) { app.ptzBusy = false; syncPtzControls(); }
  }
}
async function sendPtzCommand(command) {
  const cameraID = app.ptzCameraID;
  const session = app.ptzSession;
  if (!cameraID || !app.ptzLoaded || app.ptzBusy || !app.ptzSaved?.enabled
    || JSON.stringify(ptzFormSettings()) !== JSON.stringify(app.ptzSaved)
    || !["up", "down", "left", "right", "home", "probe"].includes(command)) return;
  app.ptzBusy = true;
  syncPtzControls();
  inlineError("#ptz-error", null);
  try {
    const result = await api(`${ptzPath(cameraID)}/command`, {method: "POST", body: JSON.stringify({command})});
    if (app.ptzCameraID !== cameraID || app.ptzSession !== session) return;
    if (result?.accepted !== true) throw new Error("PTZ command was not accepted.");
    $("#ptz-status").textContent = command === "probe" ? "Checking camera connection…" : "Camera command queued.";
  } catch {
    if (app.ptzCameraID === cameraID && app.ptzSession === session) inlineError("#ptz-error", "PTZ command failed. Check the camera connection and saved account.");
  } finally {
    if (app.ptzCameraID === cameraID && app.ptzSession === session) { app.ptzBusy = false; syncPtzControls(); }
  }
}

function openCamera(camera = null) {
  app.editingCamera = camera;
  const form = $("#camera-form");
  form.reset();
  form.elements.name.value = camera?.name || "";
  form.elements.location.value = camera?.location || "";
  form.elements.source_type.value = camera?.source_type || "ip_camera";
  form.elements.source.value = "";
  $("#camera-video-mode").value = "upload";
  $("#camera-video-file").value = "";
  $("#camera-upload-status").hidden = true;
  $("#camera-enabled").checked = camera?.enabled ?? true;
  $("#camera-dialog-title").textContent = camera ? "Edit camera source" : "Connect a camera";
  $("#camera-submit").innerHTML = `Save camera${icon("arrow")}`;
  const roi = camera?.roi || [];
  $("#roi-enabled").checked = roi.length > 0;
  if (roi.length) {
    $("#roi-left").value = Math.min(...roi.map((point) => point[0]));
    $("#roi-top").value = Math.min(...roi.map((point) => point[1]));
    $("#roi-right").value = Math.max(...roi.map((point) => point[0]));
    $("#roi-bottom").value = Math.max(...roi.map((point) => point[1]));
  }
  inlineError("#camera-error", null);
  updateSourceForm();
  renderROI();
  openDialog("#camera-dialog");
}

async function saveCamera(event) {
  event.preventDefault();
  if (app.cameraSaving) return;
  const form = event.currentTarget;
  const editingCamera = app.editingCamera;
  const data = {
    name: form.elements.name.value.trim(), location: form.elements.location.value.trim(),
    source_type: form.elements.source_type.value, source: form.elements.source.value.trim(),
    enabled: $("#camera-enabled").checked,
    restricted_zones: editingCamera?.restricted_zones || [], roi: [],
  };
  const uploadMode = data.source_type === "video" && $("#camera-video-mode").value !== "path";
  const file = uploadMode ? $("#camera-video-file").files?.[0] : null;
  const submit = $("#camera-submit");
  let disabledControls = [];
  app.cameraSaving = true;
  inlineError("#camera-error", null);
  try {
    if (uploadMode && !file && editingCamera?.source_type !== "video") throw new Error("Choose a video file to upload.");
    if (file && (!file.size || file.size > 2 * 1024 ** 3)) throw new Error("Choose a nonempty video up to 2 GiB.");
    if (uploadMode) data.source = "";
    if ($( "#roi-enabled").checked) {
      const [l, t, r, b] = ["left", "top", "right", "bottom"].map((key) => Number($(`#roi-${key}`).value));
      if (![l, t, r, b].every((value) => Number.isFinite(value) && value >= 0 && value <= 1) || l >= r || t >= b) throw new Error("ROI right and bottom must be greater than left and top, with all values between 0 and 1.");
      data.roi = [[l, t], [r, t], [r, b], [l, b]];
    }
    if (data.source_type === "webcam" && data.source !== "" && !/^\d+$/.test(data.source)) throw new Error("Webcam index must be a nonnegative integer.");
    if (editingCamera && isRunning(editingCamera)) {
      if (!await confirmAction("Update a running camera?", "The camera will need to stop to update its source and recognition area.", "Stop & save")) return;
      await api(`/api/cameras/${encodeURIComponent(editingCamera.id)}/stop`, {method: "POST"});
    }
    disabledControls = $$("input,select,button", form).map((element) => [element, element.disabled]);
    disabledControls.forEach(([element]) => { element.disabled = true; });
    submit.disabled = true;
    if (file) {
      const upload = new FormData();
      upload.append("file", file);
      for (const key of ["name", "location", "enabled"]) upload.append(key, String(data[key]));
      for (const key of ["roi", "restricted_zones"]) upload.append(key, JSON.stringify(data[key]));
      if (editingCamera) upload.append("camera_id", editingCamera.id);
      submit.textContent = "Uploading video…";
      $("#camera-upload-status").hidden = false;
      $("#camera-upload-status").textContent = "Uploading and checking the recording… Keep this dialog open.";
      await api("/api/cameras/upload-video", {method: "POST", body: upload}, 600000);
    } else {
      await api(editingCamera ? `/api/cameras/${encodeURIComponent(editingCamera.id)}` : "/api/cameras", {
        method: editingCamera ? "PUT" : "POST", body: JSON.stringify(data),
      });
    }
    $("#camera-dialog").close();
    toast(data.source_type === "video" ? "Video saved. Start it to track bodies and faces."
      : editingCamera ? "Camera updated. Start it when you’re ready." : "Camera added. Start it when you’re ready.");
    await refresh();
  } catch (error) {
    const staleSourceTypes = error.status === 422 && Array.isArray(error.details)
      && error.details.some((item) => item.type === "literal_error" && (item.loc || []).includes("source_type"));
    inlineError("#camera-error", staleSourceTypes
      ? "The dashboard server is still running an older version. Restart the Python dashboard server, then save again. Your camera details are still in this form."
      : error);
  } finally {
    app.cameraSaving = false;
    disabledControls.forEach(([element, disabled]) => { element.disabled = disabled; });
    submit.disabled = false;
    submit.innerHTML = `Save camera${icon("arrow")}`;
    $("#camera-upload-status").hidden = true;
  }
}

function clearSamples() {
  app.samples.forEach((sample) => URL.revokeObjectURL(sample.url));
  app.samples = [];
  $("#enroll-files").value = "";
  renderSamples();
}

function renderSamples() {
  $("#sample-count").textContent = app.samples.length;
  $("#sample-grid").innerHTML = app.samples.length ? app.samples.map((sample, index) =>
    `<div class="sample-thumb"><img src="${sample.url}" alt="Reference image ${index + 1}"><span class="sample-number">${index + 1}</span><button type="button" data-remove-sample="${index}" aria-label="Remove reference image ${index + 1}">${icon("close")}</button></div>`
  ).join("") : `<div class="sample-empty">Your reference images will appear here.</div>`;
}

function addSample(file) {
  if (!file.type.startsWith("image/")) { toast(`${file.name}: choose an image file.`, true); return; }
  if (app.samples.length >= 5) { toast("Use up to 5 reference images: frontal, slight left/right, and a slight downward tilt.", true); return; }
  app.samples.push({file, url: URL.createObjectURL(file)});
  renderSamples();
}

function stopWebcam() {
  app.webcam?.getTracks().forEach((track) => track.stop());
  app.webcam = null;
  const video = $("#webcam-video");
  video.srcObject = null;
  video.hidden = true;
  $("#webcam-placeholder").hidden = false;
  $("#capture-webcam-button").disabled = true;
  $("#open-webcam").disabled = false;
}

function updateCameraSelect() {
  const select = $("#enroll-camera-select");
  const selected = select.value;
  const cameras = (app.state.cameras || []).filter((camera) => camera.status === "running");
  select.innerHTML = cameras.length ? cameras.map((camera) => `<option value="${escapeHTML(camera.id)}">${escapeHTML(camera.name)}</option>`).join("") : `<option value="">No running cameras</option>`;
  if (cameras.some((camera) => camera.id === selected)) select.value = selected;
  $("#capture-stream-button").disabled = !cameras.length;
}

function switchCaptureTab(tab) {
  if (tab !== "webcam") stopWebcam();
  app.captureTab = tab;
  $$("[data-capture-tab]").forEach((button) => button.classList.toggle("selected", button.dataset.captureTab === tab));
  $$(".capture-source").forEach((element) => { element.hidden = element.id !== `capture-${tab}`; });
  if (tab === "stream") updateCameraSelect();
}

function resetEnrollmentForm() {
  app.enrollingIdentity = null;
  $("#enroll-form").reset();
  clearSamples();
  stopWebcam();
  $("#enroll-identity").value = "";
  $("#enroll-identity").readOnly = false;
  $("#enroll-name").value = "";
  $("#enroll-name").readOnly = false;
  $("#enroll-role").value = "Student";
  $("#enroll-role").disabled = false;
  $("#enroll-session").value = "";
  $("#enroll-session").readOnly = false;
  $("#enroll-access").checked = true;
  $("#enroll-access").disabled = false;
  $("#enroll-mode-help").hidden = true;
  $("#enroll-dialog-title").textContent = "Add a familiar face";
  $("#enroll-submit").innerHTML = `Enroll person${icon("arrow")}`;
  inlineError("#enroll-error", null);
  $("#enroll-results").hidden = true;
}

function openEnroll(person = null) {
  if (app.enrollmentBusy) { toast("Wait for the current enrollment to finish."); return; }
  resetEnrollmentForm();
  app.enrollingIdentity = person?.identity || null;
  $("#enroll-identity").value = person?.student_id || person?.identity || "";
  $("#enroll-identity").readOnly = Boolean(person);
  $("#enroll-name").value = person?.name || "";
  $("#enroll-role").value = person?.role || "Student";
  $("#enroll-session").value = person?.lab_session || "";
  $("#enroll-access").checked = person?.access_enabled !== false;
  $("#enroll-name").readOnly = Boolean(person);
  $("#enroll-session").readOnly = Boolean(person);
  $("#enroll-role").disabled = Boolean(person);
  $("#enroll-access").disabled = Boolean(person);
  $("#enroll-mode-help").hidden = !person;
  $("#enroll-mode-help").textContent = person ? "These photos are added to this person’s saved enrollment. To change profile details, use Edit on their person card." : "";
  $("#enroll-dialog-title").textContent = person ? `Add reference photos for ${person.name || person.identity}` : "Add a familiar face";
  $("#enroll-submit").innerHTML = `${person ? "Add references" : "Enroll person"}${icon("arrow")}`;
  switchCaptureTab("upload");
  openDialog("#enroll-dialog");
}

async function openWebcam() {
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Webcam access requires localhost or HTTPS. You can upload reference images instead.");
    $("#open-webcam").disabled = true;
    const stream = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 1280}, height: {ideal: 720}}, audio: false});
    if (!$("#enroll-dialog").open || app.captureTab !== "webcam") { stream.getTracks().forEach((track) => track.stop()); return; }
    app.webcam = stream;
    const video = $("#webcam-video");
    video.srcObject = stream;
    video.hidden = false;
    $("#webcam-placeholder").hidden = true;
    await video.play();
    $("#capture-webcam-button").disabled = false;
    inlineError("#enroll-error", null);
  } catch (error) {
    stopWebcam();
    inlineError("#enroll-error", `Could not open the webcam: ${error.message}`);
  }
}

function captureWebcam() {
  const video = $("#webcam-video");
  if (!video.videoWidth || !video.videoHeight) { toast("Wait for the webcam preview before capturing.", true); return; }
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (blob && $("#enroll-dialog").open) addSample(new File([blob], `webcam-${Date.now()}.jpg`, {type: "image/jpeg"}));
  }, "image/jpeg", 0.95);
}

async function captureStream() {
  const id = $("#enroll-camera-select").value;
  if (!id) return;
  const button = $("#capture-stream-button");
  button.disabled = true;
  try {
    const blob = await requestWithDeadline(`/api/cameras/${encodeURIComponent(id)}/snapshot.jpg?t=${Date.now()}`, {}, async (response) => {
      if (!response.ok) throw new Error("No frame is available from this camera yet. Wait a moment and try again.");
      return response.blob();
    });
    if ($( "#enroll-dialog").open) addSample(new File([blob], `camera-${Date.now()}.jpg`, {type: "image/jpeg"}));
    inlineError("#enroll-error", null);
  } catch (error) { inlineError("#enroll-error", error); }
  finally { button.disabled = false; }
}

async function enroll(event) {
  event.preventDefault();
  if (app.enrollmentBusy) return;
  inlineError("#enroll-error", null);
  const studentID = $("#enroll-identity").value.trim();
  const updateExisting = Boolean(app.enrollingIdentity);
  if (!updateExisting && app.people.some((person) => person.identity === studentID || person.student_id === studentID)) {
    inlineError("#enroll-error", "This ID is already registered. Use a unique student / staff ID for a new person, or choose Add references on the existing person's card.");
    return;
  }
  if (app.samples.length < 3 || app.samples.length > 5) { inlineError("#enroll-error", "Capture or upload 3 to 5 clear reference images from slightly different angles."); return; }
  const data = new FormData();
  data.append("identity", app.enrollingIdentity || studentID);
  data.append("update_existing", String(updateExisting));
  data.append("profile", JSON.stringify({student_id: studentID, name: $("#enroll-name").value.trim(), role: $("#enroll-role").value, lab_session: $("#enroll-session").value.trim(), access_enabled: $("#enroll-access").checked}));
  app.samples.forEach((sample) => data.append("files", sample.file));
  const button = $("#enroll-submit");
  const controls = $$("input,select,button", $("#enroll-form")).map((element) => [element, element.disabled]);
  controls.forEach(([element]) => { element.disabled = true; });
  app.enrollmentBusy = true;
  button.disabled = true;
  button.textContent = "Checking reference images…";
  try {
    const result = await api("/api/people/enroll", {method: "POST", body: data});
    if (result.accepted) {
      $("#enroll-dialog").close();
      resetEnrollmentForm();
      toast(`${updateExisting ? "Added references for" : "Enrolled"} ${result.identity} with ${result.accepted} accepted ${result.accepted === 1 ? "image" : "images"}.`);
    } else {
      const container = $("#enroll-results");
      container.hidden = false;
      container.innerHTML = `<strong>Reference images need another look.</strong>${number(result.accepted)} accepted · ${number(result.skipped)} skipped${result.total_samples != null ? ` · ${number(result.total_samples)} total reference samples` : ""}${result.rejections?.length ? `<ul>${result.rejections.map((reason) => `<li>${escapeHTML(reason).replaceAll("_", " ")}</li>`).join("")}</ul>` : ""}`;
    }
    await refresh();
  } catch (error) { inlineError("#enroll-error", error); }
  finally {
    app.enrollmentBusy = false;
    controls.forEach(([element, disabled]) => { element.disabled = disabled; });
    button.disabled = false;
    button.innerHTML = `${app.enrollingIdentity ? "Add references" : "Enroll person"}${icon("arrow")}`;
  }
}

const settingsGroups = [
  {title: "Execution & stream budget", description: "Choose hardware and share its processing capacity.", wide: true, fields: [
    ["app.device", "Processing device", "select", ["cpu", "cuda"], "CPU is the default. CUDA requires explicit NVIDIA setup."],
    ["runtime.max_active_cameras", "Maximum active cameras", "number", [1, 10, 1]],
    ["runtime.target_fps", "Capture processing rate", "number", [1, 30, 0.5], "Frame pacing before inference sampling."],
    ["runtime.inference_stride", "Run inference every N frames", "number", [1, 30, 1], "A stride of 3 keeps the preview responsive between AI updates."],
    ["runtime.preview_fps", "Preview refresh rate", "number", [1, 30, 0.5]],
    ["runtime.preview_width", "Preview width (px)", "number", [320, 1920, 1]],
    ["runtime.jpeg_quality", "Preview JPEG quality", "number", [30, 95, 1]],
  ]},
  {title: "Face detection", description: "SCRFD with five facial landmarks.", fields: [
    ["app.detector.path", "Detector ONNX path", "text", null, "Use a SCRFD keypoint model (9-output or compatible 15-output export).", true],
    ["app.detector.input_size", "Detector input size", "detector-size", null, "Choose a size or enter width and height below. Smaller inputs can improve speed but may miss distant faces.", true],
    ["app.detector.input_size.0", "Input width", "number", [32, 4096, 32]],
    ["app.detector.input_size.1", "Input height", "number", [32, 4096, 32]],
    ["app.detector.score_threshold", "Detection threshold", "number", [0.1, 0.99, 0.01]],
    ["app.detector.nms_threshold", "NMS threshold", "number", [0.01, 0.99, 0.01]],
  ]},
  {title: "Tracking", description: "Preserve track IDs through short interruptions.", fields: [
    ["app.tracker.activation_threshold", "Track activation threshold", "number", [0.11, 0.89, 0.01]],
    ["app.tracker.lost_track_buffer", "Lost track buffer (frames)", "number", [1, 600, 1]],
    ["app.tracker.matching_threshold", "Association threshold", "number", [0.01, 1, 0.01]],
    ["app.tracker.minimum_consecutive_frames", "Minimum consecutive frames", "number", [1, 30, 1]],
  ]},
  {title: "Motion gating", description: "Skip AI work on quiet, empty scenes while keeping periodic scans.", fields: [
    ["app.motion.enabled", "Skip quiet empty frames", "checkbox", null, "CPU motion checks can skip GPU inference in an empty scene. Active people, verification, and periodic scans keep the pipeline awake."],
    ["app.motion.algorithm", "CPU motion method", "select", ["mog2", "absdiff"], "MOG2 adapts its background model; frame difference compares small grayscale images."],
    ["app.motion.width", "Motion check width (px)", "number", [64, 640, 1]],
    ["app.motion.pixel_threshold", "Pixel change threshold", "number", [1, 255, 1]],
    ["app.motion.min_changed_fraction", "Minimum changed fraction", "number", [0.0001, 1, 0.0001], "Fraction of the small grayscale image that must change. Smaller values detect subtler motion."],
    ["app.motion.check_interval_seconds", "Maximum quiet scan interval (seconds)", "number", [0.1, 10, 0.1], "Force an AI scan at this interval even without motion; movement does not guarantee a usable face."],
    ["app.motion.hold_seconds", "Keep awake after motion (seconds)", "number", [0, 30, 0.1]],
    ["app.motion.warmup_frames", "Initial scan frames", "number", [1, 30, 1]],
  ]},
  {title: "GPU batching", description: "Combine simultaneous camera frames into one detector call.", fields: [
    ["runtime.batching_enabled", "Batch detector frames", "checkbox", null, "Combines ready frames across cameras. Partial batches flush after a short wait; offline cameras do not hold them up."],
    ["runtime.max_batch_size", "Maximum batch size", "number", [1, 4, 1]],
    ["runtime.batch_wait_ms", "Maximum batch wait (ms)", "number", [0, 20, 1]],
  ]},
  {title: "Body tracking", description: "Track people after face verification, including while facing away.", fields: [
    ["app.body.enabled", "Track person bodies", "checkbox", null, "Requires the person-detector ONNX file. A visible body can retain a face-verified identity; a new body still needs a face."],
    ["app.body.path", "Person detector ONNX path", "text", null, "Use a supported raw-output YOLOv8n or YOLO11n ONNX export.", true],
    ["app.body.input_size.0", "Body detector width", "number", [32, 4096, 32]],
    ["app.body.input_size.1", "Body detector height", "number", [32, 4096, 32]],
    ["app.body.score_threshold", "Person detection threshold", "number", [0.1, 0.99, 0.01]],
    ["app.body.nms_threshold", "Person NMS threshold", "number", [0.01, 0.99, 0.01]],
  ]},
  {title: "Appearance re-link", description: "Suggest a previous body after an interruption; face confirmation remains required.", fields: [
    ["app.body_reid.enabled", "Enable appearance candidates", "checkbox", null, "Requires a compatible OSNet ONNX model and body tracking. Clothing similarity creates a tentative link, not authorization."],
    ["app.body_reid.path", "Body Re-ID ONNX path", "text", null, "Use the documented RGB / ImageNet-normalized OSNet export.", true],
    ["app.body_reid.similarity_threshold", "Appearance similarity threshold", "number", [0.5, 1, 0.01], "Calibrate on representative footage. Similar clothing can confuse appearance models."],
    ["app.body_reid.margin", "Appearance best / second-best margin", "number", [0.01, 2, 0.01]],
    ["app.body_reid.ttl_seconds", "Appearance cache TTL (seconds)", "number", [1, 300, 1]],
    ["app.body_reid.max_entries", "Appearance cache limit", "number", [1, 2048, 1]],
    ["app.body_reid.every_n_frames", "Appearance sampling: every N frames", "number", [1, 120, 1]],
  ]},
  {title: "Recognition & tracklet averaging", description: "Compare normalized embeddings with the local gallery.", fields: [
    ["app.recognition.path", "Recognizer ONNX path", "text", null, "Changing this model requires re-enrollment with its matching embeddings.", true],
    ["app.recognition.gallery", "Local gallery (.npz path)", "text", null, "Choose a new .npz path when switching models. Enroll new references there; the old gallery is preserved.", true],
    ["app.recognition.family", "Model preprocessing", "select", ["arcface", "adaface"]],
    ["app.recognition.threshold", "Cosine match threshold", "number", [-1, 1, 0.01], "Similarity is a cosine score, not a confidence probability."],
    ["app.recognition.margin", "Best / second-best margin", "number", [0, 2, 0.01]],
    ["app.recognition.ema_alpha", "New embedding weight (EMA)", "number", [0.01, 1, 0.01]],
    ["app.recognition.min_samples", "Minimum accepted samples", "number", [3, 1000, 1]],
    ["app.recognition.confirm_matches", "Consecutive confirming matches", "number", [1, 1000, 1]],
    ["app.recognition.acquisition_every_n_frames", "Initial verification: every N frames", "number", [1, 1000, 1], "Use 1 to sample each accepted frame while a new face is Verifying, so brief appearances can collect evidence quickly."],
    ["app.recognition.every_n_frames", "After initial verification: every N frames", "number", [1, 1000, 1], "Controls later recognition checks after the initial sample burst. Locked authorized tracks skip extra recognition while visible."],
    ["app.recognition.max_idle_frames", "Tracklet expiry (frames)", "number", [1, 10000, 1]],
    ["app.recognition.unknown_min_samples", "Samples before unrecognized review", "number", [3, 100, 1], "Use at least as many accepted samples as authorization requires."],
    ["app.recognition.unknown_threshold", "Unrecognized below (cosine)", "number", [-1, 1, 0.01], "Keep this below the authorization threshold. Scores in between remain Verifying."],
    ["app.recognition.lock_authorized", "Lock confirmed identity for each track", "checkbox", null, "Confirmed tracks stay locked while visible. New tracks try the live-session cache first; a cache miss needs fresh verification.", true],
  ]},
  {title: "Session cache & expiry records", description: "Keep verified identities in memory while new tracks reconnect.", fields: [
    ["app.sessions.enabled", "Enable live session matching", "checkbox", null, "Tries the small session cache before searching the full enrollment gallery."],
    ["app.sessions.ttl_seconds", "Session TTL (seconds)", "number", [60, 3600, 30], "900 seconds is 15 minutes without a verified sighting."],
    ["app.sessions.rejoin_threshold", "Session re-link threshold", "number", [0.5, 1, 0.01], "Uses a clean crop and stricter cosine matching to an already verified session."],
    ["app.sessions.rejoin_margin", "Session best / second-best margin", "number", [0.01, 2, 0.01]],
    ["app.sessions.max_sessions", "Maximum in-memory sessions", "number", [1, 4096, 1]],
    ["app.sessions.record_mode", "Attendance write mode", "select", ["expiry_only", "daily_and_sessions"], "Expiry-only stores one summary after TTL, including first_seen and last_seen."],
  ]},
  {title: "Quality & pose gate", description: "Reject weak crops before recognition runs.", fields: [
    ["app.quality.edge_margin_px", "Ignore frame-edge margin (px)", "number", [0, 1000, 1], "Face boxes touching this border are discarded before tracking and recognition. Use 0 to disable."],
    ["app.quality.min_face_size", "Minimum face edge (px)", "number", [8, 2000, 1]],
    ["app.quality.min_blur_variance", "Minimum sharpness variance", "number", [0, 10000, 1]],
    ["app.quality.min_detection_score", "Minimum detection confidence", "number", [0, 1, 0.01]],
    ["app.quality.max_roll_degrees", "Maximum roll (degrees)", "number", [0, 90, 1]],
    ["app.quality.max_yaw_ratio", "Maximum yaw proxy ratio", "number", [0.01, 5, 0.01], "Five-point geometry proxy; this value is not a yaw angle."],
    ["app.quality.min_pitch_ratio", "Minimum pitch proxy ratio", "number", [0, 1, 0.01]],
    ["app.quality.max_pitch_ratio", "Maximum pitch proxy ratio", "number", [0, 1, 0.01], "Tune pose ratios on representative camera clips."],
  ]},
  {title: "Supervisor review & webhook", description: "Keep local reviews and choose how supervisors receive them.", wide: true, fields: [
    ["app.supervision.enabled", "Record attendance & review alerts", "checkbox", null, "Pauses both new attendance and review alerts when disabled. Verifying tracks do not create alerts."],
    ["app.supervision.delivery_mode", "Review destination", "select", ["webhook", "telegram", "dashboard"]],
    ["app.supervision.telegram_bot_token_env", "Telegram bot token variable name", "text", null, "Store the token in this server environment variable."],
    ["app.supervision.telegram_chat_id_env", "Telegram chat ID variable name", "text", null, "Store the supervisor's chat ID in this server environment variable."],
    ["app.supervision.unknown_cooldown_seconds", "Repeat-review cooldown (seconds)", "number", [1, 86400, 1]],
    ["app.supervision.unknown_similarity_threshold", "Repeated-face similarity", "number", [0.01, 1, 0.01], "Cosine threshold for grouping repeated reviews; this does not authorize a person."],
    ["app.supervision.image_retention_days", "Keep review images (days)", "number", [1, 365, 1]],
    ["app.supervision.max_alert_images", "Maximum review images", "number", [1, 5000, 1]],
    ["app.supervision.webhook_url_env", "Webhook URL variable name", "text", null, "Enter the environment variable's name, not the endpoint URL."],
    ["app.supervision.webhook_token_env", "Webhook token variable name", "text", null, "Enter the environment variable's name, not the token."],
  ]},
];

const settingDefaults = {
  "runtime.inference_stride": 3,
  "app.motion.enabled": false, "app.motion.width": 320,
  "app.motion.pixel_threshold": 20, "app.motion.min_changed_fraction": .01,
  "app.motion.check_interval_seconds": 1, "app.motion.hold_seconds": 1,
  "app.motion.warmup_frames": 3,
  "app.sessions.enabled": true, "app.sessions.ttl_seconds": 900,
  "app.sessions.rejoin_threshold": .65, "app.sessions.rejoin_margin": .12,
  "app.sessions.max_sessions": 4096, "app.sessions.record_mode": "expiry_only",
  "app.quality.edge_margin_px": 30,
  "app.recognition.threshold": 0.45, "app.recognition.ema_alpha": 0.3,
  "app.recognition.min_samples": 3, "app.recognition.confirm_matches": 3,
  "app.recognition.acquisition_every_n_frames": 1,
  "app.recognition.unknown_min_samples": 5, "app.recognition.unknown_threshold": 0.38,
  "app.recognition.lock_authorized": true,
  "app.supervision.enabled": true, "app.supervision.delivery_mode": "webhook",
  "app.supervision.unknown_cooldown_seconds": 600, "app.supervision.unknown_similarity_threshold": 0.6,
  "app.supervision.image_retention_days": 7, "app.supervision.max_alert_images": 500,
  "app.supervision.webhook_url_env": "CHOKEPOINT_ALERT_WEBHOOK_URL",
  "app.supervision.webhook_token_env": "CHOKEPOINT_ALERT_WEBHOOK_TOKEN",
  "app.supervision.telegram_bot_token_env": "CHOKEPOINT_TELEGRAM_BOT_TOKEN",
  "app.supervision.telegram_chat_id_env": "CHOKEPOINT_TELEGRAM_CHAT_ID",
};

function readPath(object, path) { return path.split(".").reduce((value, key) => value?.[key], object); }
function writePath(object, path, value) {
  const keys = path.split(".");
  const leaf = keys.pop();
  const parent = keys.reduce((node, key) => node[key] ??= {}, object);
  parent[leaf] = value;
}

const detectorSizeChoices = [
  ["416x416", "416 x 416 (CPU)"],
  ["640x640", "640 × 640 · square"],
  ["640x384", "640 × 384 · wide"],
  ["480x480", "480 × 480 · square"],
  ["512x288", "512 × 288 · wide"],
  ["416x256", "416 × 256 · wide"],
  ["320x320", "320 × 320 · square"],
];

function detectorSizeControl(size) {
  const key = Array.isArray(size) ? size.join("x") : "";
  const known = detectorSizeChoices.some(([value]) => value === key);
  const customLabel = known ? "Custom size" : `Custom · ${(size || []).join(" × ")}`;
  return `<select data-detector-size aria-label="Detector input size">${detectorSizeChoices.map(([value, label]) => `<option value="${value}"${key === value ? " selected" : ""}>${label}</option>`).join("")}<option value="custom"${known ? "" : " selected"}>${escapeHTML(customLabel)}</option></select>`;
}

function syncDetectorSizeChoice() {
  const choice = $("[data-detector-size]");
  const width = $('[data-setting="app.detector.input_size.0"]');
  const height = $('[data-setting="app.detector.input_size.1"]');
  if (!choice || !width || !height) return;
  const key = `${Number(width.value)}x${Number(height.value)}`;
  const known = detectorSizeChoices.some(([value]) => value === key);
  choice.value = known ? key : "custom";
  choice.querySelector('[value="custom"]').textContent = known || !width.value || !height.value
    ? "Custom size" : `Custom · ${width.value} × ${height.value}`;
}

function chooseDetectorSize(value) {
  if (value === "custom") { revealSetting("app.detector.input_size.0"); return; }
  if (!detectorSizeChoices.some(([key]) => key === value)) return;
  const [width, height] = value.split("x");
  $('[data-setting="app.detector.input_size.0"]').value = width;
  $('[data-setting="app.detector.input_size.1"]').value = height;
  syncDetectorSizeChoice();
  markSettingsDirty();
  $$("[data-preset]").forEach((button) => button.classList.remove("selected"));
}

function supportsSetting(path) {
  if (["runtime.batching_enabled", "runtime.max_batch_size", "runtime.batch_wait_ms"].includes(path)) return app.settings?.runtime?.batching_enabled != null;
  if (path === "app.motion.algorithm") return app.settings?.app?.motion?.algorithm != null;
  if (path.startsWith("app.motion.")) return Boolean(app.settings?.app?.motion);
  if (path.startsWith("app.body.")) return Boolean(app.settings?.app?.body);
  if (path.startsWith("app.body_reid.")) return Boolean(app.settings?.app?.body_reid);
  if (path.startsWith("app.sessions.")) return Boolean(app.settings?.app?.sessions);
  if (path === "app.quality.edge_margin_px") return app.settings?.app?.quality?.edge_margin_px != null;
  return true;
}

function settingControl(field, labelOverride = null) {
  const [path, originalLabel, type, options, help, full] = field;
  const label = labelOverride || originalLabel;
  const id = `setting-${path.replaceAll(".", "-")}`;
  const isDevice = path === "app.device";
  const value = isDevice ? effectiveProcessingDevice() : readPath(app.settings, path) ?? settingDefaults[path];
  const optionNames = {cpu: "CPU", cuda: "NVIDIA CUDA", mog2: "Adaptive background · MOG2", absdiff: "Frame difference · absdiff", arcface: "ArcFace · RGB", adaface: "AdaFace · BGR", expiry_only: "Session expiry only", daily_and_sessions: "Daily attendance + session summaries", webhook: "Webhook + dashboard", telegram: "Telegram + dashboard", dashboard: "Dashboard only"};
  const optionName = option => optionNames[option] || option;
  const choices = options;
  const control = type === "detector-size" ? detectorSizeControl(value).replace("<select data-detector-size ", `<select data-detector-size id="${id}" `)
    : type === "checkbox" ? `<span class="settings-checkbox"><input id="${id}" data-setting="${path}" type="checkbox"${value ? " checked" : ""}>Enabled</span>`
      : ["select", "number-select"].includes(type) ? `<select id="${id}" data-setting="${path}"${type === "number-select" ? ' data-setting-number="true"' : ""}${isDevice ? ` data-device-initial="${value}"${processingDeviceLocked() ? " disabled" : ""}` : ""}>${choices.map((option) => `<option value="${option}"${option === value ? " selected" : ""}${isDevice && !processingDeviceAvailable(option) ? " disabled" : ""}>${escapeHTML(optionName(option))}</option>`).join("")}</select>`
        : `<input id="${id}" data-setting="${path}" type="${type}" value="${escapeHTML(value ?? "")}" required${type === "number" ? ` min="${options[0]}" max="${options[1]}" step="${options[2]}"` : ""}>`;
  return `<div class="setting-field${full && type === "text" ? " full" : ""}"><label for="${id}"><span class="setting-label">${escapeHTML(label)}</span>${control}</label>${help ? `<details class="setting-help"><summary aria-label="Help for ${escapeHTML(label)}" title="Help">?</summary><p>${escapeHTML(help)}</p></details>` : ""}</div>`;
}

function runtimeDeviceOverride() {
  const override = app.state.runtime?.device_override;
  return ["cpu", "cuda"].includes(override) ? override : null;
}

function effectiveProcessingDevice() {
  const device = runtimeDeviceOverride() || app.state.runtime?.requested_device || app.settings?.app?.device;
  return ["cpu", "cuda"].includes(device) ? device : "cpu";
}

function processingDeviceLocked() {
  return (app.state.cameras || []).some(isRunning) || Number(app.state.metrics?.running_cameras || 0) > 0;
}

function processingDeviceAvailable(device) {
  if (["auto", "cpu"].includes(device)) return true;
  const runtime = app.state.runtime || {};
  if (!Array.isArray(runtime.available_providers)) return true;
  if (!runtime.available_providers.includes("CUDAExecutionProvider")) return false;
  if (device === "cuda") return true;
  return false;
}

function pendingProcessingDevice() {
  const device = $('[data-setting="app.device"]');
  if (device?.dataset.setting !== "app.device" || device.disabled) return null;
  const initial = device.dataset.deviceInitial || effectiveProcessingDevice();
  return ["cpu", "cuda"].includes(device.value) && device.value !== initial
    ? device.value : null;
}

function renderRuntimeDeviceOverride() {
  const device = $('[data-setting="app.device"]');
  if (device?.dataset.setting === "app.device") {
    const initial = device.dataset.deviceInitial;
    if (!initial || device.value === initial) {
      device.value = effectiveProcessingDevice();
      device.dataset.deviceInitial = device.value;
    }
    device.disabled = processingDeviceLocked();
    for (const option of device.options || []) option.disabled = !processingDeviceAvailable(option.value);
  }
  const note = $("#runtime-device-note");
  if (note) {
    const runtime = app.state.runtime || {};
    const messages = [];
    if (processingDeviceLocked()) messages.push("Stop cameras to switch processing device.");
    else messages.push("Choose a processing device, then Apply changes.");
    if (Array.isArray(runtime.available_providers) && !processingDeviceAvailable("cuda")) {
      messages.push("This runtime uses CPU. Run Run-CUDA.cmd only if NVIDIA CUDA support is needed.");
    }
    note.hidden = false;
    note.textContent = messages.join(" ");
  }
}

function revealSetting(path) {
  const control = $(`[data-setting="${path}"]`);
  const section = control?.closest?.("details[data-settings-group]");
  if (section) section.open = true;
  control?.focus?.();
}

function modelProfilesFromResponse(response) {
  const ids = new Set(["standard", "fast-detection", "edge"]);
  return Array.isArray(response?.profiles) ? response.profiles.filter((profile) =>
    profile && ids.has(profile.id) && typeof profile.label === "string"
    && typeof profile.detector_path === "string"
    && (!profile.recognizer_path || typeof profile.recognizer_path === "string")
    && (!profile.gallery_path || typeof profile.gallery_path === "string")) : [];
}

function modelProfileMarkup() {
  if (!app.modelProfiles.length) return "";
  return `<div class="model-profile-controls"><label for="model-profile-choice">Model profile<select id="model-profile-choice" data-model-profile><option value="custom">Keep current / custom models</option>${app.modelProfiles.map((profile) => `<option value="${escapeHTML(profile.id)}"${profile.available === true ? "" : " disabled"}>${escapeHTML(profile.label)}${profile.available === true ? "" : " · weights missing"}</option>`).join("")}</select></label><p class="model-profile-notice" data-model-profile-notice hidden></p></div>`;
}

function modelPathKey(value) { return String(value || "").replaceAll("\\", "/").toLowerCase(); }

function syncModelProfileChoice() {
  if (!app.modelProfiles.length) return;
  const select = $("[data-model-profile]");
  if (!select) return;
  const detector = $('[data-setting="app.detector.path"]')?.value;
  const recognizer = $('[data-setting="app.recognition.path"]')?.value;
  const family = $('[data-setting="app.recognition.family"]')?.value;
  const gallery = $('[data-setting="app.recognition.gallery"]')?.value;
  // Full pairs take priority over the detector-only profile.
  const profiles = [...app.modelProfiles].sort((left, right) => Number(Boolean(right.recognizer_path)) - Number(Boolean(left.recognizer_path)));
  const selected = profiles.find((profile) => modelPathKey(profile.detector_path) === modelPathKey(detector)
    && (!profile.recognizer_path || modelPathKey(profile.recognizer_path) === modelPathKey(recognizer))
    && (!profile.family || profile.family === family));
  select.value = selected?.id || "custom";
  const changedRecognizer = modelPathKey(recognizer) !== modelPathKey(app.settings?.app?.recognition?.path)
    || family !== app.settings?.app?.recognition?.family;
  const changedGallery = modelPathKey(gallery) !== modelPathKey(app.settings?.app?.recognition?.gallery);
  const notice = $("[data-model-profile-notice]");
  if (!notice) return;
  notice.hidden = !changedRecognizer && !changedGallery;
  notice.classList.toggle("requires-enrollment", changedRecognizer);
  notice.textContent = changedRecognizer
    ? "Recognition model changed: enroll face references for this model in its separate gallery. Existing embeddings cannot be transferred; the previous gallery file is preserved."
    : changedGallery ? "Gallery changed. Use enrollments made with the selected recognition model." : "";
}

function applyModelProfile(id) {
  const profile = app.modelProfiles.find((item) => item.id === id);
  if (!profile || profile.available !== true) { syncModelProfileChoice(); return; }
  const changes = {"app.detector.path": profile.detector_path};
  if (profile.recognizer_path) changes["app.recognition.path"] = profile.recognizer_path;
  if (profile.gallery_path) changes["app.recognition.gallery"] = profile.gallery_path;
  if (profile.family) changes["app.recognition.family"] = profile.family;
  for (const [path, value] of Object.entries(changes)) {
    const field = $(`[data-setting="${path}"]`);
    if (field) field.value = value;
  }
  syncModelProfileChoice();
  markSettingsDirty();
  $$("[data-preset]").forEach((button) => button.classList.remove("selected"));
  toast(profile.recognizer_path ? "Model profile staged. Review the gallery and enrollment notice before applying." : "Detector profile staged. Your recognizer and gallery are unchanged.");
}

function performanceDiagnosticsMarkup() {
  return `<div class="panel performance-diagnostics"><div class="section-heading"><h2>Live performance</h2><span class="muted" id="performance-budget"></span></div><div class="performance-table-scroll"><table class="performance-table performance-summary-table"><thead><tr><th>Camera</th><th>Input FPS</th><th>AI FPS</th><th>Preview FPS</th><th>Frame age</th></tr></thead><tbody id="performance-summary-body"><tr><td colspan="5">No cameras running.</td></tr></tbody></table></div><details class="stage-details"><summary>Stage timings &amp; skipped frames</summary><p class="field-help">Rolling 95th percentile, up to 120 samples. Quiet skips do not count as AI inferences. Frame age measures local decode-to-preview delay.</p><div class="performance-table-scroll"><table class="performance-table"><thead><tr><th>Camera</th><th>Incoming</th><th>AI FPS</th><th>Preview</th><th>Face detect</th><th>Body detect</th><th>Recognition</th><th>Body Re-ID</th><th>Model wait</th><th>JPEG</th><th>Local frame age</th><th>Capture skips</th><th>Stride</th><th>Stride skips</th><th>Queue drops</th><th>Quiet skips</th></tr></thead><tbody id="performance-camera-body"><tr><td colspan="16">Start a camera to measure its stages.</td></tr></tbody></table></div></details></div>`;
}

function renderSettings() {
  if (!app.settings) return;
  const openGroups = new Set($$("#settings-sections details[data-settings-group][open]").map((node) => node.dataset.settingsGroup));
  const all = settingsGroups.flatMap((group) => group.fields).filter(([path]) => supportsSetting(path));
  const findField = (path) => all.find(([key]) => key === path);
  const quick = [
    ["app.device", "Hardware"], ["runtime.target_fps", "Processing FPS"],
    ["runtime.preview_fps", "Preview FPS"], ["runtime.inference_stride", "Inference stride"], ["runtime.max_active_cameras", "Active camera limit"],
    ["app.detector.input_size", "Detector size"], ["runtime.preview_width", "Preview width (px)"],
  ];
  const quickPaths = new Set(quick.map(([path]) => path));
  const models = new Set(["app.detector.path", "app.recognition.path", "app.recognition.gallery", "app.recognition.family"]);
  const rest = all.filter(([path]) => !quickPaths.has(path));
  const groups = [
    {id:"detection", title:"Video & detection", fields:rest.filter(([path]) => path === "runtime.jpeg_quality" || (path.startsWith("app.detector.") && !models.has(path)))},
    {id:"recognition", title:"Face recognition", fields:rest.filter(([path]) => path.startsWith("app.recognition.") && !models.has(path))},
    {id:"sessions", title:"Sessions & attendance", fields:rest.filter(([path]) => path.startsWith("app.sessions."))},
    {id:"quality", title:"Face quality & pose", fields:rest.filter(([path]) => path.startsWith("app.quality."))},
    {id:"tracking", title:"Tracking", fields:rest.filter(([path]) => path.startsWith("app.tracker."))},
    {id:"motion", title:"Motion gating", fields:rest.filter(([path]) => path.startsWith("app.motion."))},
    {id:"batching", title:"GPU batching", fields:rest.filter(([path]) => ["runtime.batching_enabled", "runtime.max_batch_size", "runtime.batch_wait_ms"].includes(path))},
    {id:"body", title:"Body tracking", fields:rest.filter(([path]) => path.startsWith("app.body."))},
    {id:"body-reid", title:"Appearance re-link", fields:rest.filter(([path]) => path.startsWith("app.body_reid."))},
    {id:"alerts", title:"Alerts & storage", fields:rest.filter(([path]) => path.startsWith("app.supervision."))},
    {id:"models", title:"Model files", fields:rest.filter(([path]) => models.has(path))},
  ].filter((group) => group.fields.length);
  $("#settings-sections").innerHTML = `<section class="settings-panel panel quick-settings"><div class="section-heading"><h2>Quick controls</h2></div><div class="form-grid quick-fields">${quick.map(([path, label]) => findField(path) ? settingControl(findField(path), label) : "").join("")}</div></section>${performanceDiagnosticsMarkup()}<div class="advanced-settings"><div class="advanced-heading"><h2>Advanced</h2><span class="muted">Open a section to tune it</span></div>${groups.map((group) => `<details class="settings-group panel" data-settings-group="${group.id}"${openGroups.has(group.id) ? " open" : ""}><summary><span>${group.title}</span><span class="settings-group-count">${group.fields.length}</span></summary>${group.id === "models" ? modelProfileMarkup() : group.id === "batching" ? '<p class="acceleration-status" data-batching-status></p>' : ""}<div class="form-grid advanced-fields">${group.fields.map((field) => settingControl(field)).join("")}</div></details>`).join("")}</div>`;
  syncModelProfileChoice();
  renderAccelerationStatus();
  renderRuntimeDeviceOverride();
  markSettingsDirty(false);
  renderPerformanceDiagnostics();
}

function markSettingsDirty(dirty = true) {
  app.settingsDirty = dirty;
  $("#settings-dirty").textContent = dirty ? "You have unapplied changes" : "Configuration is up to date";
  $("#settings-save").disabled = !dirty;
  $("#settings-discard").disabled = !dirty;
  $(".settings-savebar").classList.toggle("dirty", dirty);
}

function applyPreset(preset) {
  const presets = {
    low: {"app.device": "cpu", "runtime.max_active_cameras": 1, "runtime.target_fps": 20, "runtime.preview_fps": 20, "runtime.inference_stride": 3, "runtime.preview_width": 960, "runtime.jpeg_quality": 80, "runtime.batching_enabled": false, "app.motion.enabled": false, "app.detector.path": "models/scrfd_2.5g_bnkps.onnx", "app.detector.input_size.0": 416, "app.detector.input_size.1": 416, "app.detector.score_threshold": .55, "app.body.enabled": true, "app.body.input_size.0": 416, "app.body.input_size.1": 416, "app.quality.min_face_size": 40, "app.quality.min_detection_score": .55, "app.recognition.path": "models/w600k_mbf.onnx", "app.recognition.gallery": "data/gallery_mbf.npz", "app.recognition.family": "arcface", "app.recognition.margin": .06, "app.recognition.confirm_matches": 3},
    balanced: {"runtime.inference_stride": 1, "runtime.target_fps": 10, "runtime.preview_fps": 4, "runtime.preview_width": 960, "runtime.jpeg_quality": 80, "app.recognition.every_n_frames": 3, "app.detector.input_size.0": 640, "app.detector.input_size.1": 640},
    accuracy: {"runtime.inference_stride": 1, "runtime.target_fps": 15, "runtime.preview_fps": 5, "runtime.preview_width": 1280, "runtime.jpeg_quality": 85, "app.recognition.every_n_frames": 1, "app.detector.input_size.0": 640, "app.detector.input_size.1": 640},
    power4: {"runtime.inference_stride": 1, "runtime.target_fps": 4, "runtime.preview_fps": 24, "runtime.preview_width": 960, "runtime.jpeg_quality": 80, "app.motion.enabled": true},
  };
  if (!presets[preset]) return;
  for (const [path, value] of Object.entries(presets[preset])) {
    if (!supportsSetting(path)) continue;
    const input = $(`[data-setting="${path}"]`);
    if (input) {
      if (input.type === "checkbox") input.checked = Boolean(value);
      else input.value = value;
    }
  }
  syncDetectorSizeChoice();
  markSettingsDirty();
  $$("[data-preset]").forEach((button) => button.classList.toggle("selected", button.dataset.preset === preset));
  toast("Preset fields updated. Review and apply when ready.");
}

function readSettingsForm() {
  const settings = clone(app.settings);
  const deviceChange = pendingProcessingDevice();
  for (const field of $$("[data-setting]")) {
    if (field.dataset.setting === "app.device" && !deviceChange) continue;
    writePath(settings, field.dataset.setting, field.type === "checkbox" ? field.checked : field.type === "number" || field.dataset.settingNumber === "true" ? Number(field.value) : field.value);
  }
  return settings;
}

function isCapacityOnlyChange(current, proposed) {
  const before = clone(current);
  const after = clone(proposed);
  const oldCap = before.runtime?.max_active_cameras;
  const newCap = after.runtime?.max_active_cameras;
  if (oldCap == null || newCap == null || oldCap === newCap) return false;
  after.runtime.max_active_cameras = oldCap;
  return JSON.stringify(before) === JSON.stringify(after);
}

async function saveSettings(event) {
  event.preventDefault();
  if (!app.settings || !app.settingsDirty) return;
  const settings = readSettingsForm();
  const deviceChange = pendingProcessingDevice();
  if (deviceChange && !processingDeviceAvailable(deviceChange)) {
    toast("CUDA is unavailable in this runtime. Run Run-CUDA.cmd to prepare GPU mode.", true);
    return;
  }
  const capacityOnly = !deviceChange && isCapacityOnlyChange(app.settings, settings);
  const running = (app.state.cameras || []).filter(isRunning).length;
  if (running && !capacityOnly && !await confirmAction("Apply settings & restart cameras?", `This stops ${running} active ${running === 1 ? "camera" : "cameras"}, saves your settings, and restarts the same sources. Track IDs and averaging begin fresh.`, "Apply & restart cameras")) return;
  const button = $("#settings-save");
  button.disabled = true;
  button.textContent = "Applying settings…";
  try {
    const deviceQuery = deviceChange ? `&device=${encodeURIComponent(deviceChange)}` : "";
    const result = await api(`/api/settings?restart=${running && !capacityOnly ? "true" : "false"}${deviceQuery}`, {method: "PUT", body: JSON.stringify(settings)});
    app.settings = result.settings || settings;
    if (deviceChange) {
      app.state.runtime = {...app.state.runtime, device_override:null, requested_device:deviceChange, configured_device:deviceChange};
      const device = $('[data-setting="app.device"]');
      if (device?.dataset.setting === "app.device") device.dataset.deviceInitial = deviceChange;
    }
    renderSettings();
    toast(result.errors?.length ? `Settings saved. Some cameras need attention: ${result.errors.map((error) => typeof error === "string" ? error : JSON.stringify(error)).join("; ")}` : capacityOnly ? "Camera limit updated." : "Settings applied.", Boolean(result.errors?.length));
    await refresh();
  } catch (error) { toast(error.message, true); button.disabled = false; }
  finally { button.textContent = !capacityOnly && (app.state.metrics?.running_cameras || 0) ? "Apply & restart cameras" : "Apply changes"; }
}

async function performAction(action, button) {
  if (action === "fullscreen-camera") { await toggleCameraFullscreen(button); return; }
  if (action === "acknowledge-alert") { await acknowledgeAlert(button.dataset.alertId, button); return; }
  const cameraID = button.closest("[data-camera]")?.dataset.camera;
  const camera = (app.state.cameras || []).find((item) => item.id === cameraID);
  if (action === "add-camera") {
    if ((app.state.cameras || []).length >= 10) { toast("Your workspace already has 10 cameras. Remove a source before adding another.", true); return; }
    openCamera(); return;
  }
  if (action === "edit-camera") { openCamera(camera); return; }
  if (action === "ptz-camera") { await openPtz(camera); return; }
  if (action === "enroll") { openEnroll(); return; }
  const person = app.people.find((item) => item.identity === button.dataset.identity);
  if (action === "edit-person") { openPerson(person); return; }
  if (action === "enroll-person") { openEnroll(person); return; }
  if (action === "model-help") {
    await confirmAction("Connect your ONNX models", "1. Place a SCRFD-10GF model with five keypoints in your models folder.\n\n2. Add a compatible ArcFace or exported AdaFace recognition model.\n\n3. Set both paths and the matching preprocessing family in Performance, then apply.\n\nSee docs/MODELS.md in the project folder for exact export contracts and source links.", "Got it");
    return;
  }
  try {
    if (action === "toggle-person-access") {
      if (!person) return;
      const enable = person.access_enabled === false;
      if (!enable && !await confirmAction(`Revoke access for ${person.name || person.identity}?`, "Their face enrollment stays available, and confirmed sightings will show Access denied.", "Revoke access", true)) return;
      await api(`/api/people/${encodeURIComponent(person.identity)}`, {method:"PUT", body:JSON.stringify({access_enabled:enable})});
      toast(enable ? "Access restored." : "Access revoked.");
      await refreshClasses();
    } else if (action === "toggle-class-access") {
      const enabled = button.dataset.enabled === "true";
      if (!enabled && !await confirmAction(`Revoke ${button.dataset.session}?`, "This applies to every registered student or staff member assigned to this session.", "Revoke class", true)) return;
      await api(`/api/classes/${encodeURIComponent(button.dataset.session)}?enabled=${enabled}`, {method:"PUT"});
      toast(enabled ? "Class access restored." : "Class access revoked.");
      await refreshClasses();
    } else if (action === "delete-camera") {
      if (!await confirmAction(`Remove ${camera?.name || "camera"}?`, "This stops the stream and removes its saved source. Your identity gallery is kept.", "Remove camera", true)) return;
      await api(`/api/cameras/${encodeURIComponent(cameraID)}`, {method: "DELETE"});
      toast("Camera removed.");
    } else if (action === "delete-person") {
      const identity = button.dataset.identity;
      if (!await confirmAction(`Remove ${identity}?`, "This deletes their local enrollment embeddings. You can enroll them again with new reference images.", "Remove person", true)) return;
      await api(`/api/people/${encodeURIComponent(identity)}`, {method: "DELETE"});
      toast(`${identity} removed from the gallery.`);
    } else if (["start-camera", "stop-camera"].includes(action)) {
      button.disabled = true;
      await api(`/api/cameras/${encodeURIComponent(cameraID)}/${action === "start-camera" ? "start" : "stop"}`, {method: "POST"});
    } else if (["start-all", "stop-all"].includes(action)) {
      if (action === "stop-all" && (app.state.metrics?.running_cameras || 0) && !await confirmAction("Stop all active cameras?", "All running sources will stop. Your cameras and enrolled identities stay saved.", "Stop all cameras")) return;
      button.disabled = true;
      const result = await api(`/api/cameras/${action}`, {method: "POST"});
      if (result.errors?.length) toast(result.errors.map((error) => typeof error === "string" ? error : JSON.stringify(error)).join("; "), true);
    }
    await refresh();
    if (app.view === "people") await refreshClasses();
  } catch (error) { toast(error.message, true); }
  finally { button.disabled = false; }
}

document.addEventListener("click", (event) => {
  const navigation = event.target.closest("[data-view]");
  if (navigation) { navigate(navigation.dataset.view); return; }
  const close = event.target.closest("[data-close]");
  if (close) { $(`#${close.dataset.close}`).close(); return; }
  const action = event.target.closest("[data-action]");
  if (action) { performAction(action.dataset.action, action); return; }
  const ptzCommand = event.target.closest("[data-ptz-command]");
  if (ptzCommand && !ptzCommand.disabled) { sendPtzCommand(ptzCommand.dataset.ptzCommand); return; }
  const filter = event.target.closest("[data-event-filter]");
  if (filter) {
    app.eventFilter = filter.dataset.eventFilter;
    $$("[data-event-filter]").forEach((button) => button.classList.toggle("selected", button === filter));
    renderEvents(); return;
  }
  const alertFilter = event.target.closest("[data-alert-filter]");
  if (alertFilter) {
    app.alertFilter = alertFilter.dataset.alertFilter;
    $$("[data-alert-filter]").forEach((button) => button.classList.toggle("selected", button === alertFilter));
    renderAlerts(); return;
  }
  const preset = event.target.closest("[data-preset]");
  if (preset) { applyPreset(preset.dataset.preset); return; }
  const capture = event.target.closest("[data-capture-tab]");
  if (capture) { switchCaptureTab(capture.dataset.captureTab); return; }
  const remove = event.target.closest("[data-remove-sample]");
  if (remove) {
    const [sample] = app.samples.splice(Number(remove.dataset.removeSample), 1);
    URL.revokeObjectURL(sample.url);
    renderSamples();
  }
  if (!event.target.closest("#sidebar") && !event.target.closest("#menu-toggle")) $("#sidebar").classList.remove("open");
});

$("#menu-toggle").addEventListener("click", () => $("#sidebar").classList.toggle("open"));
$("#person-form").addEventListener("submit", savePerson);
$("#reload-classes").addEventListener("click", refreshClasses);
$("#incident-search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  app.alertQuery = {q: $("#incident-search").value.trim(), day: $("#incident-day").value, event_type: $("#incident-type").value};
  refreshRecords();
});
$("#incident-clear").addEventListener("click", () => {
  $("#incident-search-form").reset();
  app.alertQuery = {q:"", day:"", event_type:""};
  refreshRecords();
});
$("#camera-form").addEventListener("submit", saveCamera);
$("#ptz-form").addEventListener("submit", savePtz);
$("#tracking-camera").addEventListener("change", () => { app.trackingCameraID = $("#tracking-camera").value; loadTrackingSettings(); });
$("#tracking-auto").addEventListener("change", toggleTracking);
$("#tracking-settings-form").addEventListener("submit", saveTrackingMovement);
$("#tracking-reload").addEventListener("click", loadTrackingSettings);
$("#tracking-manual").addEventListener("click", () => { const camera = app.state.cameras.find(item => item.id === app.trackingCameraID); if (camera) openPtz(camera); });
$("#ptz-form").addEventListener("input", syncPtzControls);
$("#ptz-dialog").addEventListener("close", () => { clearTimeout(app.ptzStatusTimer); app.ptzCameraID = null; app.ptzLoaded = false; app.ptzSession++; });
$("#camera-source-type").addEventListener("change", updateSourceForm);
$("#camera-video-mode").addEventListener("change", updateSourceForm);
$("#camera-video-file").addEventListener("change", () => {
  const file = $("#camera-video-file").files?.[0];
  const name = $("#camera-form").elements.name;
  if (file && !name.value.trim()) name.value = file.name.replace(/\.[^.]+$/, "").slice(0, 80);
  updateSourceForm();
});
$("#camera-dialog").addEventListener("cancel", (event) => { if (app.cameraSaving) event.preventDefault(); });
for (const id of ["roi-enabled", "roi-left", "roi-top", "roi-right", "roi-bottom"]) $(`#${id}`).addEventListener("input", renderROI);
$("#people-search").addEventListener("input", renderPeople);
$("#attendance-search").addEventListener("input", renderAttendance);
$("#attendance-day").addEventListener("input", renderAttendance);
$("#attendance-clear").addEventListener("click", () => {
  $("#attendance-search").value = $("#attendance-day").value = "";
  renderAttendance();
});
$("#enroll-files").addEventListener("change", (event) => {
  [...event.target.files].forEach(addSample);
  event.target.value = "";
});
$("#open-webcam").addEventListener("click", openWebcam);
$("#capture-webcam-button").addEventListener("click", captureWebcam);
$("#capture-stream-button").addEventListener("click", captureStream);
$("#enroll-form").addEventListener("submit", enroll);
$("#enroll-dialog").addEventListener("cancel", (event) => { if (app.enrollmentBusy) event.preventDefault(); });
$("#enroll-dialog").addEventListener("close", () => { stopWebcam(); clearSamples(); });
$("#settings-form").addEventListener("input", (event) => {
  if (event.target.matches("[data-setting]")) {
    if (event.target.dataset.setting.startsWith("app.detector.input_size.")) syncDetectorSizeChoice();
    if (["app.detector.path", "app.recognition.path", "app.recognition.gallery", "app.recognition.family"].includes(event.target.dataset.setting)) syncModelProfileChoice();
    markSettingsDirty();
    $$("[data-preset]").forEach((button) => button.classList.remove("selected"));
  }
});
$("#settings-form").addEventListener("change", (event) => {
  if (event.target.dataset.setting === "app.device") markSettingsDirty();
  if (event.target.matches("[data-detector-size]")) chooseDetectorSize(event.target.value);
  if (event.target.matches("[data-model-profile]")) applyModelProfile(event.target.value);
});
$("#settings-form").addEventListener("invalid", (event) => {
  for (let node = event.target.parentElement; node; node = node.parentElement) {
    if (node.tagName === "DETAILS") node.open = true;
  }
}, true);
$("#settings-form").addEventListener("submit", saveSettings);
$("#settings-discard").addEventListener("click", () => { renderSettings(); $$("[data-preset]").forEach((button) => button.classList.remove("selected")); });
window.addEventListener("hashchange", () => navigate(location.hash.slice(1), false));
window.addEventListener("beforeunload", (event) => {
  stopWebcam();
  clearAllPreviews();
  if (app.settingsDirty) { event.preventDefault(); event.returnValue = ""; }
});
document.addEventListener("visibilitychange", () => { if (document.hidden) { stopWebcam(); clearAllPreviews(); } else refresh(); });

async function initialize() {
  navigate(location.hash.slice(1) || "overview");
  try {
    const [settings, profiles] = await Promise.allSettled([api("/api/settings"), api("/api/model-profiles")]);
    if (profiles.status === "fulfilled") app.modelProfiles = modelProfilesFromResponse(profiles.value);
    if (settings.status !== "fulfilled") throw settings.reason;
    app.settings = settings.value;
    renderSettings();
  } catch (error) {
    $("#settings-sections").innerHTML = `<div class="form-error">Could not load settings. ${escapeHTML(error.message)} Reload the page after the server is available.</div>`;
  }
  await refresh();
  schedulePreviewRefresh();
  setInterval(refresh, 1000);
}

initialize();
