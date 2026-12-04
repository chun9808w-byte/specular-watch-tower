const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../src/chokepoint/web/app.js"), "utf8");
const html = fs.readFileSync(path.join(__dirname, "../src/chokepoint/web/index.html"), "utf8");

function page() {
  const elements = new Map();
  const createElement = () => ({
    value: "", type: "text", dataset: {}, textContent: "", innerHTML: "", hidden: false,
    disabled: false, checked: false, open: false, addEventListener() {},
    querySelectorAll() { return []; },
    setAttribute() {}, removeAttribute(name) { delete this[name]; },
    classList: {toggle() {}, remove() {}, add() {}},
  });
  const find = (selector) => {
    if (!elements.has(selector)) elements.set(selector, createElement());
    return elements.get(selector);
  };
  const context = vm.createContext({
    document: {hidden: false, querySelector: find, querySelectorAll: () => [], addEventListener() {}},
    window: {addEventListener() {}}, location: {hash: ""}, history: {replaceState() {}},
    FormData: class {}, console,
    fetch() { throw new Error("Frontend tests must not access the network"); },
  });
  vm.runInContext(source.replace(/\ninitialize\(\);\s*$/, "\n"), context);
  vm.runInContext("toast = () => {};", context);
  const run = (script) => vm.runInContext(script, context);
  const value = (expression) => JSON.parse(run(`JSON.stringify(${expression})`));
  return {context, elements, find, run, value};
}

test("records poll only the active view and never overlap an in-flight request", async () => {
  const p = page();
  p.run("globalThis.calls=[]; api=async (url)=>{calls.push(url); return {};};");
  for (const view of ["overview", "cameras", "people", "performance", "activity"]) {
    p.run(`app.view=${JSON.stringify(view)};`);
    await p.run("refreshRecords()");
  }
  assert.deepEqual(p.value("calls"), []);
  p.run("app.view='attendance'; api=(url)=>{calls.push(url); return new Promise(resolve=>{globalThis.release=resolve;});};");
  const pending = p.run("refreshRecords()");
  await p.run("refreshRecords()");
  assert.deepEqual(p.value("calls"), ["/api/attendance"]);
  p.run("release({attendance:[]});");
  await pending;
  p.run("app.view='alerts'; api=async (url)=>{calls.push(url);return {alerts:[],status:{}};};");
  await p.run("refreshRecords()");
  assert.deepEqual(p.value("calls"), ["/api/attendance", "/api/alerts"]);
  p.context.document.hidden = true;
  await p.run("refreshRecords()");
  assert.equal(p.value("calls.length"), 2);
});

test("a review request completing after navigation creates no hidden image requests", async () => {
  const p = page();
  p.run("app.view='alerts'; api=()=>new Promise(resolve=>{globalThis.release=resolve;});");
  const pending = p.run("refreshRecords()");
  p.run("app.view='overview'; release({alerts:[{id:'late',status:'UNAUTHORIZED',image_available:true}],status:{}});");
  await pending;
  assert.equal(p.find("#alerts-list").innerHTML, "");
  assert.equal(p.value("app.alertsLoaded"), true);
  assert.equal(p.value("app.recordsLoading"), false);
});

test("leaving Alerts removes image sources and invalidates its render cache", () => {
  const p = page();
  const image = {src: "/api/alerts/example/image.jpg", removeAttribute(name) { delete this[name]; }};
  p.context.document.querySelectorAll = (selector) => selector === "#alerts-list img" ? [image] : [];
  p.run("app.view='alerts'; stopWebcam=()=>{}; renderCameraGrids=()=>{};");
  p.find("#alerts-list").dataset.renderKey = "previous";
  p.run("navigate('overview',false)");
  assert.equal(image.src, undefined);
  assert.equal(p.find("#alerts-list").dataset.renderKey, "");
});

test("attendance filters by stored day and person or camera, escaping every record field", () => {
  const p = page();
  p.run(`app.view='attendance';app.attendanceLoaded=true;app.attendance=${JSON.stringify([
    {identity: '<img src=x onerror="bad">', day: "2026-10-31", camera_name: "North <gate>", track_id: '<svg onload="bad">', time: "2026-10-31T10:00:00Z", similarity: .75},
    {identity: "Alice", day: "2026-10-30", camera_name: "South", time: "2026-10-30T10:00:00Z", similarity: .8},
  ])};renderAttendance();`);
  const markup = p.find("#attendance-table-body").innerHTML;
  assert.match(markup, /&lt;img src=x onerror=&quot;bad&quot;&gt;/);
  assert.match(markup, /North &lt;gate&gt;/);
  assert.match(markup, /Track &lt;svg onload=&quot;bad&quot;&gt;/);
  assert.doesNotMatch(markup, /<img|<svg onload/);
  p.find("#attendance-day").value = "2026-10-31";
  p.find("#attendance-search").value = "north";
  p.run("renderAttendance()");
  assert.doesNotMatch(p.find("#attendance-table-body").innerHTML, /Alice/);
  assert.equal(p.find("#attendance-visible").textContent, "1");
  p.find("#attendance-search").value = "no match";
  p.run("renderAttendance()");
  assert.match(p.find("#attendance-table-body").innerHTML, /No records match/);
  assert.match(html, /href="\/api\/attendance\.csv"/);
  assert.match(html, /latest 10,000 saved records/);
});

test("only unauthorized decisions become review cards, with safe encoded URLs and fields", () => {
  const p = page();
  const id = 'review/"<bad>?';
  p.run(`app.view='alerts';app.alertsLoaded=true;app.alertStatus={webhook_configured:false};app.alerts=${JSON.stringify([
    {id, status: "UNAUTHORIZED", camera_name: '<img src=x onerror="bad">', track_id: '<script>bad</script>', time: "2026-10-31T10:00:00Z", similarity: .2, samples: 5, image_available: true, acknowledged: false, delivery_status: "not_configured"},
    {id: "pending-face", status: "PENDING", image_available: true},
    {id: "authorized-face", status: "AUTHORIZED", image_available: true},
  ])};renderAlerts();`);
  const markup = p.find("#alerts-list").innerHTML;
  assert.match(markup, /Unrecognized · review/);
  assert.match(markup, /5 accepted samples/);
  assert.ok(markup.includes(`/api/alerts/${encodeURIComponent(id)}/image.jpg`));
  assert.match(markup, /data-alert-id="review\/&quot;&lt;bad&gt;\?"/);
  assert.match(markup, /&lt;img src=x onerror=&quot;bad&quot;&gt;/);
  assert.doesNotMatch(markup, /pending-face|authorized-face|<script>|intruder/i);
  assert.equal(p.find("#alerts-open").textContent, "1");
});

test("acknowledged filters and missing images preserve manual review records", () => {
  const p = page();
  p.run(`app.view='alerts';app.alertsLoaded=true;app.alertFilter='acknowledged';app.alertStatus={};app.alerts=${JSON.stringify([
    {id: "done", status: "UNAUTHORIZED", acknowledged: true, image_available: false},
    {id: "open", status: "UNAUTHORIZED", acknowledged: false, image_available: true},
  ])};renderAlerts();`);
  const markup = p.find("#alerts-list").innerHTML;
  assert.match(markup, /Review acknowledged/);
  assert.match(markup, /Image unavailable/);
  assert.doesNotMatch(markup, /<img|data-action="acknowledge-alert"/);
  assert.equal(p.find("#alerts-open").textContent, "1");
  assert.equal(p.find("#alerts-acknowledged").textContent, "1");
});

test("enlargement is an on-demand link and leaves the review preview original", () => {
  const p = page();
  p.run(`app.view='alerts';app.alertsLoaded=true;app.alertStatus={};app.alerts=[{
    id:'saved',status:'UNAUTHORIZED',image_available:true,image_kind:'person_context',
    available_image_kinds:['face','frame'],samples:5
  }];renderAlerts();`);
  const markup = p.find("#alerts-list").innerHTML;
  assert.match(markup, /href="\/api\/alerts\/saved\/image.jpg\?kind=face&amp;scale=2"/);
  assert.match(markup, /Original retained/);
  assert.doesNotMatch(markup, /<img[^>]+scale=2/);
  assert.match(markup, /Full CCTV frame/);
});

test("unconfigured webhook and failed delivery are distinct, with environment names escaped", () => {
  const p = page();
  p.run("app.alertStatus={delivery_mode:'webhook',webhook_configured:false};app.settings={app:{supervision:{webhook_url_env:'BAD<name>',webhook_token_env:'TOKEN\"<name>'}}};renderWebhookStatus();");
  const notice = p.find("#alert-delivery-status").innerHTML;
  assert.match(notice, /Webhook not configured/);
  assert.match(notice, /BAD&lt;name&gt;/);
  assert.match(notice, /TOKEN&quot;&lt;name&gt;/);
  assert.doesNotMatch(notice, /BAD<name>/);
  assert.equal(p.run("alertDelivery({delivery_status:'failed'})"), "Webhook delivery failed");
  assert.equal(p.run("alertDelivery({delivery_status:'dashboard_only'})"), "Saved in this dashboard");
  p.run("app.alertStatus.webhook_configured=true;renderWebhookStatus();");
  assert.match(p.find("#alert-delivery-status").innerHTML, /Webhook destination configured/);
});

test("acknowledgment uses the encoded API ID and waits for server state", async () => {
  const p = page();
  p.context.button = {disabled: false};
  p.run("app.view='alerts';app.alerts=[{id:'review/x?',status:'UNAUTHORIZED',acknowledged:false}];globalThis.calls=[];api=(url,options)=>{calls.push({url,options});return new Promise(resolve=>{globalThis.release=resolve;});};refreshRecords=async()=>{globalThis.didRefresh=true;};");
  const pending = p.run("acknowledgeAlert('review/x?',button)");
  assert.equal(p.context.button.disabled, true);
  assert.equal(p.value("app.alerts[0].acknowledged"), false);
  assert.deepEqual(p.value("calls"), [{url: "/api/alerts/review%2Fx%3F/acknowledge", options: {method: "POST"}}]);
  p.run("release({ok:true});");
  await pending;
  assert.equal(p.value("didRefresh"), true);
  assert.equal(p.context.button.disabled, false);
});

test("acknowledgment failures stay visible and do not claim acknowledgment", async () => {
  const p = page();
  p.context.button = {disabled: false};
  p.run("app.view='alerts';app.alertsLoaded=true;app.alerts=[{id:'review',status:'UNAUTHORIZED',acknowledged:false}];api=async()=>{throw new Error('Review could not be saved');};");
  await p.run("acknowledgeAlert('review',button)");
  assert.equal(p.value("app.alerts[0].acknowledged"), false);
  assert.equal(p.find("#alerts-error").textContent, "Review could not be saved");
  assert.equal(p.find("#alerts-error").hidden, false);
  assert.equal(p.context.button.disabled, false);
});

test("status chips distinguish verifying, authorized locks, and unrecognized review without exposing candidates", () => {
  const p = page();
  assert.match(p.run("faceDecisionBadge({status:'PENDING',identity:'Candidate'})"), /pending.*Verifying/);
  assert.doesNotMatch(p.run("faceDecisionBadge({status:'PENDING',identity:'Candidate'})"), /Candidate/);
  assert.match(p.run("faceDecisionBadge({status:'AUTHORIZED',identity:'A<B',recognition_locked:true})"), /i-shield.*A&lt;B.*Verified.*tracking/);
  assert.match(p.run("faceDecisionBadge({status:'UNAUTHORIZED'})"), /unauthorized.*Unrecognized · review/);
  assert.equal(p.run("eventKind({type:'recognized'})"), "known");
  assert.equal(p.run("eventKind({type:'unauthorized'})"), "unknown");
  assert.equal(p.run("eventTitle({type:'pending',identity:'Candidate'})"), "Verifying face");
});

test("new settings render defaults without mutating saved config and serialize booleans as booleans", () => {
  const p = page();
  p.run("app.settings={app:{detector:{input_size:[640,384]}}};renderSettings();");
  const markup = p.find("#settings-sections").innerHTML;
  assert.match(markup, /data-setting="app.recognition.lock_authorized" type="checkbox" checked/);
  assert.match(markup, /data-setting="app.recognition.min_samples"[^>]*min="3"/);
  assert.match(markup, /data-setting="app.supervision.max_alert_images"[^>]*max="5000"/);
  assert.match(markup, /CHOKEPOINT_ALERT_WEBHOOK_URL/);
  assert.deepEqual(p.value("app.settings"), {app: {detector: {input_size: [640, 384]}}});
  const fields = [
    {type: "checkbox", checked: false, dataset: {setting: "app.recognition.lock_authorized"}},
    {type: "checkbox", checked: true, dataset: {setting: "app.supervision.enabled"}},
    {type: "number", value: "5", dataset: {setting: "app.recognition.unknown_min_samples"}},
    {type: "text", value: "MY_ENDPOINT_ENV", dataset: {setting: "app.supervision.webhook_url_env"}},
  ];
  p.context.document.querySelectorAll = (selector) => selector === "[data-setting]" ? fields : [];
  assert.deepEqual(p.value("readSettingsForm()"), {app: {
    detector: {input_size: [640, 384]},
    recognition: {lock_authorized: false, unknown_min_samples: 5},
    supervision: {enabled: true, webhook_url_env: "MY_ENDPOINT_ENV"},
  }});
  assert.deepEqual(p.value("app.settings"), {app: {detector: {input_size: [640, 384]}}});
});

test("body settings stay hidden on older servers and preserve supported values on save", () => {
  const p = page();
  p.run("app.settings={app:{detector:{input_size:[640,640]}}};renderSettings();");
  assert.doesNotMatch(p.find("#settings-sections").innerHTML, /data-setting="app.body[._]/);
  const config = {app: {detector: {input_size: [640, 640]}, body: {enabled: true,
    path: "models/yolo11n.onnx", input_size: [640, 384], score_threshold: .1, nms_threshold: .45},
    body_reid: {enabled: false, path: "models/osnet_x0_25.onnx", similarity_threshold: .85,
      margin: .1, ttl_seconds: 30, max_entries: 256, every_n_frames: 10}}};
  p.run(`app.settings=${JSON.stringify(config)};renderSettings();`);
  const html = p.find("#settings-sections").innerHTML;
  assert.match(html, /data-settings-group="body"/);
  assert.match(html, /data-settings-group="body-reid"/);
  assert.match(html, /data-setting="app.body.enabled" type="checkbox" checked/);
  assert.match(html, /data-setting="app.body_reid.enabled" type="checkbox">/);
  assert.match(html, /data-setting="app.body.input_size.1"[^>]*value="384"/);
  assert.deepEqual(p.value("app.settings"), config);
  const paths = [...html.matchAll(/data-setting="(app.body(?:_reid)?\.[^"]+)"/g)].map((match) => match[1]);
  assert.equal(paths.length, 13);
  assert.equal(new Set(paths).size, 13);
  const fields = [
    {type: "checkbox", checked: false, dataset: {setting: "app.body.enabled"}},
    {type: "number", value: "512", dataset: {setting: "app.body.input_size.0"}},
    {type: "number", value: ".9", dataset: {setting: "app.body_reid.similarity_threshold"}},
  ];
  p.context.document.querySelectorAll = (selector) => selector === "[data-setting]" ? fields : [];
  const expected = JSON.parse(JSON.stringify(config));
  expected.app.body.enabled = false;
  expected.app.body.input_size[0] = 512;
  expected.app.body_reid.similarity_threshold = .9;
  assert.deepEqual(p.value("readSettingsForm()"), expected);
  assert.deepEqual(p.value("app.settings"), config);
});

test("body badges distinguish verified tracks from appearance candidates and missing faces", () => {
  const p = page();
  assert.match(p.run("faceDecisionBadge({status:'AUTHORIZED',identity:'Known',recognition_locked:true,tracking_kind:'body',face_visible:false})"), /authorized.*Known.*Verified · body tracking/);
  const candidate = p.run("faceDecisionBadge({status:'AUTHORIZED',identity:'Candidate',appearance_pending:true,tracking_kind:'body',face_visible:false})");
  assert.match(candidate, /pending.*Appearance match · face needed/);
  assert.doesNotMatch(candidate, /Candidate|i-shield|Verified/);
  assert.match(p.run("faceDecisionBadge({status:'PENDING',tracking_kind:'body',face_visible:false})"), /pending.*Face needed/);
  assert.match(p.run("faceDecisionBadge({status:'AUTHORIZED',identity:'Known',recognition_locked:true,tracking_kind:'body',access_allowed:false})"), /unauthorized.*Access denied/);
});

test("record API errors are visible without creating review images", async () => {
  const p = page();
  p.run("app.view='alerts';api=async()=>{throw new Error('Local review storage is unavailable');};");
  await p.run("refreshRecords()");
  assert.equal(p.find("#alerts-error").textContent, "Local review storage is unavailable");
  assert.equal(p.find("#alerts-error").hidden, false);
  assert.doesNotMatch(p.find("#alerts-list").innerHTML, /<img/);
});

for (const savedInterval of [undefined, 2]) {
  test(`initial acquisition ${savedInterval === undefined ? "defaults to 1 for older config" : "preserves the configured interval"} and serializes independently`, () => {
    const p = page();
    const recognition = {every_n_frames: 5};
    if (savedInterval !== undefined) recognition.acquisition_every_n_frames = savedInterval;
    p.run(`app.settings={app:{recognition:${JSON.stringify(recognition)}}};renderSettings();`);
    const markup = p.find("#settings-sections").innerHTML;
    const value = savedInterval ?? 1;
    assert.match(markup, new RegExp(`data-setting="app.recognition.acquisition_every_n_frames"[^>]*value="${value}"`));
    assert.match(markup, /Initial verification: every N frames/);
    assert.match(markup, /After initial verification: every N frames/);
    assert.deepEqual(p.value("app.settings.app.recognition"), recognition);
    const fields = [
      {type: "number", value: String(value), dataset: {setting: "app.recognition.acquisition_every_n_frames"}},
      {type: "number", value: "5", dataset: {setting: "app.recognition.every_n_frames"}},
    ];
    p.context.document.querySelectorAll = (selector) => selector === "[data-setting]" ? fields : [];
    assert.deepEqual(p.value("readSettingsForm().app.recognition"), {every_n_frames: 5, acquisition_every_n_frames: value});
    assert.deepEqual(p.value("app.settings.app.recognition"), recognition);
  });
}

for (const imageKind of ["person_context", undefined]) {
  test(`${imageKind === "person_context" ? "person context uses a tall person view" : "legacy review images remain labeled as face crops"}`, () => {
    const p = page();
    const row = {id: "review", status: "UNAUTHORIZED", image_available: true};
    if (imageKind !== undefined) row.image_kind = imageKind;
    p.run(`app.view='alerts';app.alertsLoaded=true;app.alerts=${JSON.stringify([row])};renderAlerts();`);
    const markup = p.find("#alerts-list").innerHTML;
    if (imageKind === "person_context") {
      assert.match(markup, /class="alert-card panel person-context"/);
      assert.match(markup, /class="alert-image person-context"/);
      assert.match(markup, /alt="Visible person for manual review"/);
      assert.match(markup, /class="alert-image-kind">Person view/);
      assert.doesNotMatch(markup, /Face crop/);
    } else {
      assert.match(markup, /alt="Face crop for manual review"/);
      assert.match(markup, /class="alert-image-kind">Face crop/);
      assert.doesNotMatch(markup, /person-context|Person view/);
    }
  });
}
