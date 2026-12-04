"use strict";

(() => {
  const defaults = {
    armed: false, presence_timeout_seconds: 30, active_lab_session: "",
    human_detection_enabled: true, human_detection_fps: 2, incident_cooldown_seconds: 600,
  };
  const fieldNames = Object.keys(defaults);
  const local = {mounted: false, dirty: false, saving: false, saved: null, state: {}, zones: null};
  const find = (selector, root = document) => root.querySelector(selector);
  const html = (value) => String(value ?? "").replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[character]));
  const svgElement = (name) => document.createElementNS("http://www.w3.org/2000/svg", name);
  const settingsOnly = (value = {}) => Object.fromEntries(fieldNames.map((key) => [key,
    Object.hasOwn(value, key) ? value[key] : defaults[key],
  ]));

  function pointFromRect(x, y, rect) {
    if (![x, y, rect.left, rect.top, rect.width, rect.height].every(Number.isFinite)
      || rect.width <= 0 || rect.height <= 0) throw new Error("Camera preview has no drawable area.");
    return [Math.max(0, Math.min(1, (x - rect.left) / rect.width)),
      Math.max(0, Math.min(1, (y - rect.top) / rect.height))];
  }

  function polygonError(points) {
    if (!Array.isArray(points) || points.length < 3 || points.length > 32) return "Use 3–32 corners for each zone.";
    if (points.some((point) => !Array.isArray(point) || point.length !== 2
      || point.some((value) => !Number.isFinite(value) || value < 0 || value > 1))) return "Zone corners must be inside the image.";
    if (new Set(points.map((point) => point.join(","))).size !== points.length) return "Use distinct corners. Finish the polygon without clicking the first corner again.";
    const orient = (a, b, c) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    const onSegment = (a, b, p) => Math.abs(orient(a, b, p)) <= 1e-10
      && p[0] >= Math.min(a[0], b[0]) - 1e-10 && p[0] <= Math.max(a[0], b[0]) + 1e-10
      && p[1] >= Math.min(a[1], b[1]) - 1e-10 && p[1] <= Math.max(a[1], b[1]) + 1e-10;
    const edges = points.map((point, index) => [point, points[(index + 1) % points.length]]);
    const area = Math.abs(edges.reduce((sum, [a, b]) => sum + a[0] * b[1] - b[0] * a[1], 0)) / 2;
    if (area < 1e-6) return "Draw a zone with an area greater than zero.";
    for (let i = 0; i < edges.length; i++) {
      for (let j = i + 1; j < edges.length; j++) {
        if (j === i + 1 || (i === 0 && j === edges.length - 1)) continue;
        const [a, b] = edges[i], [c, d] = edges[j];
        if ((orient(a, b, c) * orient(a, b, d) < 0 && orient(c, d, a) * orient(c, d, b) < 0)
          || onSegment(a, b, c) || onSegment(a, b, d) || onSegment(c, d, a) || onSegment(c, d, b)) return "Zone edges must not cross or touch each other.";
      }
    }
    return "";
  }

  function mount() {
    const host = find("#facility-module");
    if (!host || local.mounted) return;
    host.innerHTML = `<div class="facility-status panel" id="facility-status" aria-live="polite"></div>
      <form id="facility-form" class="panel facility-settings">
        <div class="section-heading"><h2>Lab security & presence</h2><span class="muted">Applies without restarting face recognition</span></div>
        <div class="form-grid">
          <label class="full">After-hours security<span class="settings-checkbox"><input data-facility-field="armed" type="checkbox">Armed Mode</span><span class="field-help">When armed, a sampled human detection creates an intrusion review, including recognized staff. Disarm while the lab is open.</span></label>
          <label>Human detection<span class="settings-checkbox"><input data-facility-field="human_detection_enabled" type="checkbox">Enable CPU people detector</span><span class="field-help">Needed for armed monitoring and body-foot-point zone checks.</span></label>
          <label>Human checks per second<input data-facility-field="human_detection_fps" type="number" min="0.2" max="5" step="0.1" required><span class="field-help">Runs only for armed cameras or cameras with restricted zones. Higher rates add CPU load.</span></label>
          <label>Recent-presence window (seconds)<input data-facility-field="presence_timeout_seconds" type="number" min="5" max="600" step="1" required><span class="field-help">A person expires from the recent-sighting list after this time without a recognized face.</span></label>
          <label>Active lab session<input data-facility-field="active_lab_session" type="text" maxlength="160" placeholder="All assigned sessions"><span class="field-help">Leave blank to accept every permitted session. Otherwise use the exact assigned session name.</span></label>
          <label>Security incident cooldown (seconds)<input data-facility-field="incident_cooldown_seconds" type="number" min="1" max="86400" step="1" required><span class="field-help">Limits repeated armed/zone reviews. Unknown-face reviews have their own cooldown in Performance.</span></label>
        </div>
        <div class="inline-note facility-method"><span><strong>CPU baseline: OpenCV HOG.</strong> This detector looks for upright people in sampled images. It can miss seated, small, or occluded people. Face sightings estimate recent presence; they do not prove who remains inside the lab.</span></div>
        <p class="form-error" id="facility-error" role="alert" hidden></p>
        <div class="facility-save"><span class="muted" id="facility-dirty">Configuration is up to date</span><div class="button-row"><button class="button secondary" id="facility-discard" type="button" disabled>Discard changes</button><button class="button primary" id="facility-save" type="submit" disabled>Apply security settings</button></div></div>
      </form>
      <div class="panel facility-zones"><div class="section-heading"><h2>Restricted equipment zones</h2></div><p class="field-help">Draw polygons around equipment or racks. Reviews use a detected body's foot point inside the polygon and an unrecognized or access-denied face associated with that body. Uncertain face/body associations stay unassigned.</p><div id="facility-camera-list"></div></div>`;
    find("#facility-form").addEventListener("input", () => dirty(true));
    find("#facility-form").addEventListener("submit", saveFacility);
    find("#facility-discard").addEventListener("click", () => { writeFields(local.saved); dirty(false); setError("#facility-error", ""); });
    local.mounted = true;
  }

  function dirty(value) {
    local.dirty = value;
    find("#facility-dirty").textContent = value ? "You have unapplied changes" : "Configuration is up to date";
    find("#facility-save").disabled = find("#facility-discard").disabled = !value || local.saving;
  }

  function writeFields(options) {
    for (const key of fieldNames) {
      const field = find(`[data-facility-field="${key}"]`);
      if (field.type === "checkbox") field.checked = Boolean(options[key]);
      else field.value = String(options[key]);
    }
  }

  function readFields() {
    return Object.fromEntries(fieldNames.map((key) => {
      const field = find(`[data-facility-field="${key}"]`);
      return [key, field.type === "checkbox" ? field.checked : field.type === "number" ? Number(field.value) : field.value.trim()];
    }));
  }

  function setError(selector, message) {
    const element = find(selector);
    element.textContent = message;
    element.hidden = !message;
  }

  async function saveFacility(event) {
    event.preventDefault();
    if (local.saving || !local.dirty) return;
    const proposed = readFields();
    if (proposed.armed && !proposed.human_detection_enabled) {
      setError("#facility-error", "Enable human detection before arming the lab.");
      return;
    }
    local.saving = true;
    for (const field of find("#facility-form").querySelectorAll("[data-facility-field]")) field.disabled = true;
    dirty(true);
    setError("#facility-error", "");
    try {
      const response = await api("/api/facility", {method: "PUT", body: JSON.stringify(proposed)});
      local.saved = settingsOnly(response.facility || response.settings?.facility || response);
      if (typeof app !== "undefined" && app.settings) app.settings.facility = {...local.saved};
      writeFields(local.saved);
      local.dirty = false;
      toast(proposed.armed ? "Armed Mode enabled. Human detections will create security reviews." : "Facility settings saved.");
      await refresh();
    } catch (error) {
      setError("#facility-error", error.message || String(error));
      toast(error.message || "Could not save facility settings.", true);
    } finally {
      local.saving = false;
      for (const field of find("#facility-form").querySelectorAll("[data-facility-field]")) field.disabled = false;
      dirty(local.dirty);
    }
  }

  function renderPresence(occupancy) {
    const host = find("#presence-panel");
    if (!host) return;
    if (!occupancy) { host.hidden = true; host.textContent = ""; return; }
    host.hidden = false;
    const focused = document.activeElement;
    const focusTarget = focused?.tagName === "SUMMARY" && host.contains(focused)
      ? ".presence-disclosure > summary"
      : focused?.dataset?.view === "facility" && host.contains(focused)
        ? '[data-view="facility"]' : null;
    const expanded = find(".presence-disclosure", host)?.open === true;
    const people = Array.isArray(occupancy.people) ? [...occupancy.people].sort((a, b) =>
      Number(a.seconds_since_seen ?? Infinity) - Number(b.seconds_since_seen ?? Infinity)) : [];
    const count = Number.isFinite(Number(occupancy.count)) ? Number(occupancy.count) : people.length;
    host.classList.add("panel", "presence-panel");
    host.innerHTML = `<details class="overview-disclosure presence-disclosure"${expanded ? " open" : ""}><summary><span class="overview-summary-title">Recently seen <span class="count-pill">${html(count)}</span></span><span class="overview-summary-meta">Last ${html(occupancy.timeout_seconds ?? 30)}s</span></summary><div class="overview-disclosure-body"><div class="presence-detail-heading"><p class="field-help">Face sightings estimate presence. People out of view may still be inside.</p><button class="text-button" data-view="facility" type="button">Security settings</button></div>${people.length ? `<div class="table-scroll"><table class="event-table"><thead><tr><th>Person</th><th>Role / session</th><th>Last seen</th><th>Camera</th></tr></thead><tbody>${people.slice(0, 100).map((person) => `<tr><td><strong>${html(person.name || person.identity)}</strong><small class="presence-id">${html(person.student_id || person.identity)}</small></td><td>${html(person.role || "Student")}<small class="presence-id">${html(person.lab_session || "All sessions")}</small></td><td>${html(person.seconds_since_seen ?? "—")}s ago</td><td>${html((person.cameras || []).map((camera) => camera.camera_name || "Camera").join(", "))}</td></tr>`).join("")}</tbody></table></div>${people.length > 100 ? '<p class="field-help">Showing the latest 100 people.</p>' : ""}` : '<p class="presence-empty">No recent sightings.</p>'}</div></details>`;
    if (focusTarget) find(focusTarget, host)?.focus({preventScroll: true});
  }

  function render(state = {}) {
    local.state = state;
    renderPresence(state.occupancy);
    mount();
    if (!local.mounted) return;
    const fallback = typeof app !== "undefined" ? app.settings?.facility : null;
    const facility = state.facility || fallback || defaults;
    local.saved = settingsOnly(facility);
    if (!local.dirty && !local.saving) writeFields(local.saved);
    const status = find("#facility-status");
    status.classList.toggle("armed", Boolean(facility.armed));
    status.innerHTML = `<span class="facility-mode">${facility.armed ? "ARMED" : "DISARMED"}</span><div><strong>${facility.armed ? "After-hours human monitoring is armed" : "Normal lab monitoring"}</strong><p>${facility.armed ? "Sampled human detections can create intrusion reviews, including recognized people." : "Face recognition and permitted-person presence remain active. Arm when the lab closes."}</p>${facility.error ? `<p class="facility-runtime-error">${html(facility.error)}</p>` : ""}</div>`;
    const cameras = state.cameras || [];
    const list = find("#facility-camera-list");
    const key = JSON.stringify(cameras.map((camera) => [camera.id, camera.name, camera.status, camera.restricted_zones]));
    if (list.dataset.renderKey !== key) {
      list.dataset.renderKey = key;
      list.innerHTML = cameras.length ? cameras.map((camera) => `<div class="facility-camera-row"><div><strong>${html(camera.name)}</strong><small>${html(camera.status)} · ${(camera.restricted_zones || []).filter((zone) => zone.enabled !== false).length} enabled zones</small></div><button class="button secondary small" type="button" data-zone-editor="${html(camera.id)}">Edit zones</button></div>`).join("") : '<p class="presence-empty">Add a camera to configure its restricted zones.</p>';
    }
  }

  function makeZoneDialog() {
    if (find("#zone-dialog")) return;
    const dialog = document.createElement("dialog");
    dialog.id = "zone-dialog";
    dialog.className = "modal zone-modal";
    dialog.setAttribute("aria-labelledby", "zone-dialog-title");
    dialog.innerHTML = `<form id="zone-form"><div class="modal-heading"><div><span class="overline">EQUIPMENT BOUNDARIES</span><h2 id="zone-dialog-title">Restricted zones</h2></div><button class="icon-button" type="button" data-zone-action="close" aria-label="Close zone editor">×</button></div><div class="modal-body"><p class="field-help">Click the snapshot to place each corner, then choose Finish polygon. Use 3–32 corners; do not repeat the first corner. Foot-point crossings trigger review only when a fresh face/body association establishes an unrecognized or denied person.</p><p class="zone-image-status" id="zone-image-status" role="status">Loading camera snapshot…</p><div class="zone-stage" id="zone-stage" hidden><img id="zone-frame" alt="Camera snapshot for drawing restricted equipment zones"><svg id="zone-overlay" viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-label="Click camera image to place zone corners" role="img"></svg></div><div class="zone-draw-controls"><label class="block-label">New zone name<input id="zone-name" maxlength="80" placeholder="e.g. Server rack"></label><div class="button-row"><button class="button secondary" type="button" data-zone-action="undo">Undo corner</button><button class="button secondary" type="button" data-zone-action="clear">Clear draft</button><button class="button secondary" type="button" data-zone-action="finish">Finish polygon</button><button class="text-button" type="button" data-zone-action="reload">Refresh snapshot</button></div></div><p id="zone-draft-count" class="field-help" aria-live="polite"></p><h3 class="zone-list-heading">Saved and drafted zones</h3><div id="zone-list"></div><p class="form-error" id="zone-error" role="alert" hidden></p></div><div class="modal-footer"><button class="button secondary" type="button" data-zone-action="close">Cancel</button><button class="button primary" id="zone-save" type="submit">Save zones</button></div></form>`;
    document.body.append(dialog);
    find("#zone-overlay").addEventListener("click", (event) => {
      if (!local.zones?.imageReady || local.zones.saving) return;
      if (local.zones.points.length >= 32) { setError("#zone-error", "A zone can have at most 32 corners."); return; }
      const point = pointFromRect(event.clientX, event.clientY, event.currentTarget.getBoundingClientRect());
      local.zones.points.push(point);
      setError("#zone-error", "");
      drawZones();
    });
    find("#zone-form").addEventListener("click", (event) => {
      const action = event.target.closest("[data-zone-action]")?.dataset.zoneAction;
      if (!action || local.zones?.saving) return;
      if (action === "close") dialog.close();
      if (action === "reload") loadZoneImage();
      if (action === "undo") { local.zones.points.pop(); drawZones(); }
      if (action === "clear") { local.zones.points = []; drawZones(); }
      if (action === "finish") finishPolygon();
    });
    find("#zone-list").addEventListener("click", (event) => {
      const remove = event.target.closest("[data-remove-zone]");
      if (remove && !local.zones.saving) { local.zones.items.splice(Number(remove.dataset.removeZone), 1); drawZones(); }
    });
    find("#zone-list").addEventListener("change", (event) => {
      const checkbox = event.target.closest("[data-enable-zone]");
      if (checkbox && !local.zones.saving) { local.zones.items[Number(checkbox.dataset.enableZone)].enabled = checkbox.checked; drawZones(); }
    });
    find("#zone-form").addEventListener("submit", saveZones);
    dialog.addEventListener("close", () => {
      find("#zone-frame").removeAttribute("src");
      local.zones = null;
    });
  }

  function openZoneEditor(cameraId) {
    const camera = (local.state.cameras || []).find((item) => item.id === cameraId);
    if (!camera) { toast("Camera is no longer available. Refresh and try again.", true); return; }
    makeZoneDialog();
    local.zones = {cameraId, items: JSON.parse(JSON.stringify(camera.restricted_zones || [])), points: [], imageReady: false, saving: false, imageRequest: 0};
    find("#zone-dialog-title").textContent = `Restricted zones · ${camera.name}`;
    find("#zone-name").value = "";
    find("#zone-save").disabled = false;
    setError("#zone-error", "");
    drawZones();
    find("#zone-dialog").showModal();
    loadZoneImage();
  }

  function loadZoneImage() {
    const draft = local.zones;
    if (!draft) return;
    draft.imageReady = false;
    draft.imageRequest += 1;
    const request = draft.imageRequest;
    const image = find("#zone-frame");
    find("#zone-stage").hidden = true;
    find("#zone-image-status").textContent = "Loading camera snapshot…";
    image.onload = () => {
      if (local.zones !== draft || draft.imageRequest !== request) return;
      draft.imageReady = true;
      find("#zone-stage").hidden = false;
      find("#zone-image-status").textContent = "Snapshot ready. Click corners on the image to draw a zone.";
    };
    image.onerror = () => {
      if (local.zones !== draft || draft.imageRequest !== request) return;
      find("#zone-image-status").textContent = "No snapshot available. Start this camera and wait for a frame, then refresh the snapshot. Existing zones can still be enabled, removed, or saved.";
    };
    image.src = `/api/cameras/${encodeURIComponent(draft.cameraId)}/snapshot.jpg?zone_preview=${Date.now()}`;
  }

  function drawZones() {
    if (!local.zones) return;
    const svg = find("#zone-overlay");
    svg.replaceChildren();
    for (const zone of local.zones.items) {
      const polygon = svgElement("polygon");
      polygon.setAttribute("points", zone.polygon.map(([x, y]) => `${x * 1000},${y * 1000}`).join(" "));
      polygon.setAttribute("class", zone.enabled === false ? "zone-polygon disabled" : "zone-polygon");
      const title = svgElement("title");
      title.textContent = zone.name;
      polygon.append(title);
      svg.append(polygon);
    }
    if (local.zones.points.length) {
      const line = svgElement("polyline");
      line.setAttribute("points", local.zones.points.map(([x, y]) => `${x * 1000},${y * 1000}`).join(" "));
      line.setAttribute("class", "zone-draft-line");
      svg.append(line);
      for (const [x, y] of local.zones.points) {
        const circle = svgElement("circle");
        circle.setAttribute("cx", String(x * 1000)); circle.setAttribute("cy", String(y * 1000));
        circle.setAttribute("r", "6"); circle.setAttribute("class", "zone-draft-point");
        svg.append(circle);
      }
    }
    find("#zone-draft-count").textContent = `${local.zones.points.length} draft corners · ${local.zones.items.length}/20 zones`;
    find("#zone-list").innerHTML = local.zones.items.length ? local.zones.items.map((zone, index) => `<div class="zone-list-row"><label class="toggle-label"><input type="checkbox" data-enable-zone="${index}"${zone.enabled !== false ? " checked" : ""}>${html(zone.name)}</label><span class="muted">${zone.polygon.length} corners</span><button type="button" class="text-button" data-remove-zone="${index}">Remove</button></div>`).join("") : '<p class="field-help">No zones configured. Draw a polygon on the camera snapshot to add one.</p>';
  }

  function finishPolygon() {
    const name = find("#zone-name").value.trim();
    if (!name) { setError("#zone-error", "Enter a name for this zone."); return; }
    const error = polygonError(local.zones.points);
    if (error) { setError("#zone-error", error); return; }
    if (local.zones.items.length >= 20) { setError("#zone-error", "Use at most 20 zones per camera."); return; }
    local.zones.items.push({id: crypto.randomUUID().replace(/-/g, ""), name, polygon: local.zones.points.map((point) => [...point]), enabled: true});
    local.zones.points = [];
    find("#zone-name").value = "";
    setError("#zone-error", "");
    drawZones();
  }

  async function saveZones(event) {
    event.preventDefault();
    const draft = local.zones;
    if (!draft || draft.saving) return;
    if (draft.points.length) { setError("#zone-error", "Finish or clear the draft polygon before saving."); return; }
    draft.saving = true;
    find("#zone-save").disabled = true;
    setError("#zone-error", "");
    try {
      await api(`/api/cameras/${encodeURIComponent(draft.cameraId)}/zones`, {method: "PUT", body: JSON.stringify(draft.items)});
      toast("Restricted zones saved.");
      if (local.zones === draft) find("#zone-dialog").close();
      await refresh();
    } catch (error) {
      if (local.zones === draft) setError("#zone-error", error.message || String(error));
      toast(error.message || "Could not save restricted zones.", true);
    } finally {
      draft.saving = false;
      if (local.zones === draft) find("#zone-save").disabled = false;
    }
  }

  document.addEventListener("click", (event) => {
    const control = event.target.closest("[data-zone-editor]");
    if (control) openZoneEditor(control.dataset.zoneEditor);
  });
  window.facilityUI = {render, openZoneEditor, geometry: {pointFromRect, polygonError}};
})();
