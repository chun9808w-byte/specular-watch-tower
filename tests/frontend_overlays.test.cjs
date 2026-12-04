const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const read = (file) => fs.readFileSync(path.join(__dirname, "../src/chokepoint/web", file), "utf8");
const overlaySource = read("overlays.js");
const appSource = read("app.js").replace(/\ninitialize\(\);\s*$/, "\n");
const encoded = (value) => Buffer.from(JSON.stringify(value), "utf8").toString("base64");
const metadata = (extra = {}) => ({token: "session-1:0:1", session_id: "session-1", epoch: 0,
  sequence: 1, width: 1920, height: 1080, faces: [], human_boxes: [], zones: [], roi: [], ...extra});

function element(tag = "div") {
  const node = {tag, attributes: {}, children: [], dataset: {}, hidden: false, value: "", type: "text",
    disabled: false, checked: false, open: false, textContent: "", innerHTML: "", style: {},
    addEventListener() {}, querySelector() { return null; }, querySelectorAll() { return []; },
    classList: {add() {}, remove() {}, toggle() {}},
    setAttribute(key, value) { this.attributes[key] = value; },
    getAttribute(key) { return this.attributes[key] ?? null; },
    removeAttribute(key) { delete this.attributes[key]; },
    replaceChildren(...children) { this.children = [...children]; },
    append(child) { this.children.push(child); },
  };
  Object.defineProperty(node, "src", {get() { return this.attributes.src; }, set(value) { this.attributes.src = value; }});
  return node;
}

function page(withApp = false) {
  const elements = new Map();
  const find = (selector) => {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  };
  const revoked = [], created = [];
  const context = vm.createContext({
    window: {addEventListener() {}}, document: {hidden: false, querySelector: find,
      querySelectorAll() { return []; }, addEventListener() {}, createElementNS: (_ns, tag) => element(tag)},
    atob: (value) => Buffer.from(value, "base64").toString("binary"), TextDecoder, Uint8Array,
    AbortController, setTimeout, clearTimeout, FormData: class {}, console, location: {hash: ""}, history: {replaceState() {}},
    URL: {createObjectURL(blob) { const url = `blob:test-${created.length + 1}`; created.push({blob, url}); return url; },
      revokeObjectURL(url) { revoked.push(url); }},
    fetch() { throw new Error("Test must inject a local fake transport"); },
  });
  vm.runInContext(overlaySource, context);
  if (withApp) {
    vm.runInContext(appSource, context);
    vm.runInContext("toast = () => {};", context);
  }
  const run = (code) => vm.runInContext(code, context);
  const value = (code) => JSON.parse(run(`JSON.stringify(${code})`));
  return {context, helper: context.window.previewOverlays, find, run, value, created, revoked};
}

test("metadata headers preserve Unicode labels and reject mismatched, malformed or oversized packets", () => {
  const p = page();
  const packet = metadata({faces: [{bbox: [30, 40, 130, 150], status: "AUTHORIZED", display_name: "陳 · أحمد"}]});
  assert.equal(p.helper.decodeHeader(encoded(packet), packet.token).faces[0].display_name, "陳 · أحمد");
  assert.equal(p.helper.decodeHeader(encoded(packet), "different-frame"), null);
  for (const header of [null, "", "not-base64", "====", "A".repeat(44000), Buffer.from([255, 255, 255]).toString("base64")]) {
    assert.equal(p.helper.decodeHeader(header), null);
  }
  assert.equal(p.helper.decodeHeader(encoded({...packet, width: 0})), null);
  assert.equal(p.helper.decodeHeader(encoded({...packet, faces: new Array(65).fill({})})), null);
});

test("invalid boxes and security states cannot become authorized overlays", () => {
  const p = page();
  const result = p.helper.normalize(metadata({faces: [
    {bbox: [-10, 5, 2000, 1100], status: "AUTHORIZED", access_allowed: false},
    {bbox: [0, 0, 1, 1], status: {toString: {}}},
    {bbox: [0, 0, 1, 1], status: "<script>"},
    {bbox: [10, 10, 5, 20], status: "AUTHORIZED"},
  ]}));
  assert.equal(result.faces.length, 1);
  assert.deepEqual([...result.faces[0].bbox], [0, 5, 1920, 1080]);
  assert.equal(result.faces[0].status, "UNAUTHORIZED");
  assert.match(p.helper.label(result.faces[0]), /Access denied/);
  assert.doesNotMatch(p.helper.label(result.faces[0]), /Verified|tracking/);
});

test("SVG drawings use source coordinates and letterboxing, with labels as text instead of HTML", () => {
  const p = page();
  const svg = element("svg");
  const attack = '<img src=x onerror="bad">';
  const data = p.helper.normalize(metadata({width: 640, height: 480,
    faces: [{bbox: [64, 48, 192, 240], status: "AUTHORIZED", display_name: attack, recognition_locked: true, track_id: 7}],
    zones: [{name: attack, enabled: true, polygon: [[.5,.5],[1,.5],[1,1]]}],
  }));
  p.helper.draw(svg, data);
  assert.equal(svg.attributes.viewBox, "0 0 640 480");
  assert.equal(svg.attributes.preserveAspectRatio, "xMidYMid meet");
  assert.equal(Object.hasOwn(svg.attributes, "hidden"), false);
  const rect = svg.children.find((child) => child.tag === "rect");
  assert.equal(rect.attributes.x, "64");
  assert.equal(rect.attributes.width, "128");
  assert.equal(rect.attributes.stroke, "#20c975");
  assert.ok(svg.children.some((child) => child.tag === "text" && child.textContent.includes(attack)));
  assert.ok(svg.children.every((child) => child.innerHTML === ""));
  p.helper.draw(svg, null);
  assert.equal(svg.hidden, true);
  assert.equal(Object.hasOwn(svg.attributes, "hidden"), true);
  assert.deepEqual(svg.children, []);
});

test("frame ordering rejects duplicates and earlier frames while allowing a restarted camera session", () => {
  const p = page();
  const previous = metadata({sequence: 10});
  assert.equal(p.helper.isNewer(metadata({sequence: 9}), previous), false);
  assert.equal(p.helper.isNewer(metadata({sequence: 10}), previous), false);
  assert.equal(p.helper.isNewer(metadata({sequence: 11}), previous), true);
  assert.equal(p.helper.isNewer(metadata({epoch: 1, sequence: 1}), previous), true);
  assert.equal(p.helper.isNewer(metadata({session_id: "restarted", sequence: 1}), previous), true);
});

test("face-verified body overlays retain identity while the face is turned away", () => {
  const p = page();
  const svg = element("svg");
  const data = p.helper.normalize(metadata({faces: [{bbox: [100, 100, 300, 900],
    status: "AUTHORIZED", display_name: "Verified student", tracking_kind: "body",
    face_visible: false, face_bbox: null, recognition_locked: true, track_id: 12}]}));
  p.helper.draw(svg, data);
  assert.equal(svg.children.find((child) => child.tag === "rect").attributes.stroke, "#20c975");
  assert.match(svg.children.find((child) => child.tag === "text").textContent,
    /#12 Verified student · Verified · body tracking/);
  assert.equal(svg.children.filter((child) => child.tag === "rect").length, 1);
});

test("appearance-only body candidates remain pending and never display a candidate name", () => {
  const p = page();
  const svg = element("svg");
  const data = p.helper.normalize(metadata({faces: [{bbox: [100, 100, 300, 900],
    status: "AUTHORIZED", display_name: "Tentative person", identity: "candidate-1",
    tracking_kind: "body", face_visible: false, appearance_pending: true, recognition_locked: true}]}));
  assert.equal(data.faces[0].status, "PENDING");
  p.helper.draw(svg, data);
  assert.equal(svg.children.find((child) => child.tag === "rect").attributes.stroke, "#ffd253");
  const label = svg.children.find((child) => child.tag === "text").textContent;
  assert.equal(label, "Appearance match · face needed");
  assert.doesNotMatch(label, /Tentative person|candidate-1|Verified/);
  const unknown = p.helper.normalize(metadata({faces: [{bbox: [100, 100, 300, 900],
    status: "PENDING", tracking_kind: "body", face_visible: false}]}));
  assert.equal(p.helper.label(unknown.faces[0]), "Face needed");
});

test("fresh associated face boxes draw inside body boxes and denied bodies stay red", () => {
  const p = page();
  const svg = element("svg");
  const data = p.helper.normalize(metadata({faces: [{bbox: [100, 100, 300, 900],
    face_bbox: [150, 120, 210, 180], status: "AUTHORIZED", access_allowed: false,
    tracking_kind: "body", face_visible: true, recognition_locked: true}]}));
  p.helper.draw(svg, data);
  const boxes = svg.children.filter((child) => child.tag === "rect");
  assert.equal(boxes.length, 2);
  assert.ok(boxes.every((node) => node.attributes.stroke === "#ff5757"));
  assert.equal(boxes[1].attributes.x, "150");
  assert.equal(boxes[1].attributes["stroke-dasharray"], "3 3");
  assert.match(p.helper.label(data.faces[0]), /Access denied/);
  const invalid = p.helper.normalize(metadata({faces: [{bbox: [100, 100, 300, 900],
    face_bbox: [0, 0, 210, 180], status: "PENDING", tracking_kind: "body", face_visible: true}]}));
  assert.equal(invalid.faces[0].face_bbox, null);
});

test("body-master locked identities show only a green named body even with stale face metadata", () => {
  const p = page(true);
  const svg = element("svg");
  const data = p.helper.normalize(metadata({faces: [{bbox: [100, 100, 300, 900],
    face_bbox: [150, 120, 210, 180], status: "AUTHORIZED", tracking_kind: "body",
    face_visible: true, face_locked: true, recognition_status: "RECOGNIZED",
    name: "Student account", display_name: "Student display name", track_id: 12}]}));
  p.helper.draw(svg, data);
  const boxes = svg.children.filter((node) => node.tag === "rect");
  assert.equal(boxes.length, 1);
  assert.equal(boxes[0].attributes.stroke, "#20c975");
  assert.equal(svg.children.find((node) => node.tag === "text").textContent, "#12 Student display name");
  assert.equal(data.faces[0].face_bbox, null);
  assert.match(p.run("faceDecisionBadge({tracking_kind:'body',face_locked:true,recognition_status:'RECOGNIZED',display_name:'Student display name'})"), /Student display name/);
});

test("body-master unlocked and inconsistent locks remain red and never reveal a candidate name", () => {
  const p = page(true);
  for (const item of [
    {face_locked: false, recognition_status: "UNRECOGNIZED", access_allowed: false},
    {face_locked: true, recognition_status: "UNRECOGNIZED", access_allowed: false},
    {face_locked: true},
  ]) {
    const face = {bbox: [100, 100, 300, 900], face_bbox: [150, 120, 210, 180],
      status: "AUTHORIZED", tracking_kind: "body", face_visible: true,
      name: "Candidate name", display_name: "Candidate display", identity: "candidate-id", ...item};
    const data = p.helper.normalize(metadata({faces: [face]}));
    const svg = element("svg");
    p.helper.draw(svg, data);
    assert.equal(svg.children[0].attributes.stroke, "#ff5757");
    assert.equal(svg.children.filter((node) => node.tag === "rect").length, 2);
    assert.doesNotMatch(svg.children.find((node) => node.tag === "text").textContent, /Candidate|candidate-id/);
    p.context.bodyFace = face;
    const badge = p.run("faceDecisionBadge(bodyFace)");
    assert.match(badge, /Unknown/);
    assert.doesNotMatch(badge, /Candidate|candidate-id/);
  }
});

test("a locked body may still carry a distinct access-denied warning", () => {
  const p = page(true);
  const face = {bbox: [100, 100, 300, 900], status: "UNAUTHORIZED", tracking_kind: "body",
    face_locked: true, recognition_status: "RECOGNIZED", access_allowed: false, display_name: "Student"};
  const svg = element("svg");
  p.helper.draw(svg, p.helper.normalize(metadata({faces: [face]})));
  assert.equal(svg.children[0].attributes.stroke, "#20c975");
  assert.match(svg.children.find((node) => node.tag === "text").textContent, /Student · Access denied/);
  p.context.bodyFace = face;
  assert.match(p.run("faceDecisionBadge(bodyFace)"), /unauthorized.*Student · Access denied/);
});

function cameraPage() {
  const p = page(true);
  const image = element("img"), svg = element("svg"), media = element(), empty = element();
  const parts = {img: image, ".camera-overlay": svg, ".camera-media": media, ".preview-empty": empty};
  const card = {dataset: {camera: "camera/one", grid: "camera-grid", epoch: "0", previewActive: "true"},
    isConnected: true, _previewGeneration: 1, querySelector: (selector) => parts[selector]};
  media.hidden = image.hidden = svg.hidden = true;
  p.context.card = card; p.context.image = image;
  p.find("#camera-grid").querySelectorAll = (selector) => selector === ".camera-card" ? [card] : [];
  p.run("app.view='cameras';app.connected=true;app.settings={runtime:{preview_fps:30}};");
  return {...p, card, image, svg, media, empty};
}
const tick = () => new Promise((resolve) => setImmediate(resolve));
const response = (packet, token = packet?.token) => ({ok: true,
  headers: {get(name) { return name === "X-Frame-Metadata" ? packet ? encoded(packet) : null : token ?? null; }},
  async blob() { return {type: "image/jpeg", bytes: "raw pixels"}; }});

test("a raw preview receives matching SVG metadata only after its own image has decoded", async () => {
  const p = cameraPage();
  p.context.fetch = async () => response(metadata({faces: [{bbox: [60,60,160,160], status: "AUTHORIZED", display_name: "Student"}]}));
  p.run("refreshPreviews()"); await tick();
  assert.equal(p.svg.hidden, true);
  assert.equal(p.created.length, 1);
  assert.equal(p.image.src, p.created[0].url);
  p.run("finishPreview(card,image)");
  assert.equal(p.svg.hidden, false);
  assert.equal(p.media.hidden, false);
  assert.equal(p.card._overlayMetadata.sequence, 1);
  assert.equal(p.image.dataset.loading, "");
});

test("late frame responses cannot repaint overlays after navigation or camera stop", async () => {
  const p = cameraPage();
  let release;
  p.context.fetch = () => new Promise((resolve) => { release = resolve; });
  p.run("refreshPreviews()");
  const request = p.card._previewRequest;
  p.run("clearCardPreview(card); app.view='people';");
  assert.equal(request.controller.signal.aborted, true);
  release(response(metadata())); await tick();
  assert.equal(p.created.length, 0);
  assert.equal(p.svg.hidden, true);
  assert.equal(p.image.src, undefined);
});

test("malformed frame metadata falls back to raw pixels and clears any old authorized box", async () => {
  const p = cameraPage();
  p.svg.hidden = false;
  p.svg.append(element("rect"));
  p.context.fetch = async () => response(metadata(), "wrong-token");
  p.run("refreshPreviews()"); await tick(); p.run("finishPreview(card,image)");
  assert.equal(p.image.hidden, false);
  assert.equal(p.media.hidden, false);
  assert.equal(p.svg.hidden, true);
  assert.deepEqual(p.svg.children, []);
});

test("session panels escape profiles and explain durable entries without asserting a physical exit", () => {
  const p = page(true);
  p.run(`app.settings={app:{sessions:{record_mode:'expiry_only'}}};app.state.sessions=${JSON.stringify({count:1,timeout_seconds:900,people:[{identity:"<b>Student</b>",profile:{name:'<img src=x onerror="bad">',student_id:"ID&1"},seconds_since_seen:12,expires_in_seconds:888}]})};renderSessionPanel();`);
  const markup = p.find("#session-panel").innerHTML;
  assert.match(markup, /15 minutes/);
  assert.match(markup, /Entries saved immediately/);
  assert.match(markup, /&lt;img src=x onerror=&quot;bad&quot;&gt;/);
  assert.doesNotMatch(markup, /<img/);
});

test("an obsolete session history request cannot overwrite results for newer search criteria", async () => {
  const p = page(true);
  p.run("app.view='sessions';sessionHistoryHost=()=>({});globalThis.paths=[];api=(url)=>{paths.push(url);return new Promise(resolve=>{globalThis.release=resolve;});};");
  const pending = p.run("refreshSessionHistory()");
  p.run("app.sessionQuery={q:'new&day=bad',day:'2026-11-02'};release({sessions:[{identity:'old-result'}]});");
  await pending;
  assert.deepEqual(p.value("app.sessionRecords"), []);
  assert.equal(p.run("sessionHistoryPath()"), "/api/sessions?q=new%26day%3Dbad&day=2026-11-02");
});

test("Audit Log updates a reverified session in place rather than appending a second row", () => {
  const p = page(true);
  p.run(`app.state.sessions=${JSON.stringify({enabled:true,count:1,ttl_seconds:900,
    stats:{sessions_started:1,duplicate_entries_suppressed:0},
    people:[{session_id:"stable-session-1",identity:"STU-1",name:"Teammate A",
      first_seen:"2026-11-03T08:00:00+00:00",last_seen:"2026-11-03T08:00:00+00:00",
      expires_in_seconds:900,duplicate_entries_suppressed:0}]})};renderSessionAuditActive();`);
  const original = p.find("#sessions-active").innerHTML;
  p.run("app.state.sessions.people[0].last_seen='2026-11-03T08:00:05+00:00';app.state.sessions.people[0].duplicate_entries_suppressed=1;app.state.sessions.stats.duplicate_entries_suppressed=1;for(let i=0;i<5;i++)renderSessionAuditActive();");
  const markup = p.find("#sessions-active").innerHTML;
  assert.equal((markup.match(/class="session-audit-row"/g) || []).length, 1);
  assert.equal((markup.match(/stable-session-1/g) || []).length, 1);
  assert.match(markup, /1 duplicate entries suppressed/);
  assert.match(markup, /15 minutes/);
  assert.match(markup, /Active · saved/);
  assert.match(markup, /active sessions recover after an unexpected restart/);
  assert.notEqual(markup, original);
});

test("Audit Log escapes person labels and stable session identifiers", () => {
  const p = page(true);
  p.run(`app.state.sessions=${JSON.stringify({enabled:true,ttl_seconds:30,people:[{
    session_id:'" onclick="bad"><script>session</script>',identity:"<b>Student</b>",
    profile:{name:'<img src=x onerror="bad">',student_id:"ID&1"},
    first_seen:"invalid",last_seen:"invalid",expires_in_seconds:25,
    duplicate_entries_suppressed:2}]})};renderSessionAuditActive();`);
  const markup = p.find("#sessions-active").innerHTML;
  assert.match(markup, /&lt;img src=x onerror=&quot;bad&quot;&gt;/);
  assert.match(markup, /ID&amp;1/);
  assert.match(markup, /&lt;script&gt;session&lt;\/script&gt;/);
  assert.match(markup, /30 seconds/);
  assert.doesNotMatch(markup, /<img|<script|onclick="bad"/);
});

test("Audit Log distinguishes empty enabled, disabled, and unavailable cache states", () => {
  const p = page(true);
  p.run("renderSessionAuditActive();");
  assert.match(p.find("#sessions-active").innerHTML, /Session status is unavailable/);
  p.run("app.state.sessions={enabled:true,people:[],stats:{sessions_started:0,duplicate_entries_suppressed:0}};renderSessionAuditActive();");
  assert.match(p.find("#sessions-active").innerHTML, /No active sessions\. A permitted, recognized person will create one entry/);
  p.run("app.state.sessions.enabled=false;renderSessionAuditActive();");
  const markup = p.find("#sessions-active").innerHTML;
  assert.match(markup, /No active entries\. Session deduplication is disabled/);
  assert.doesNotMatch(markup, /Returning after five seconds keeps/);
});

test("Audit Log keeps completed history and CSV separate from active memory rows", () => {
  const p = page(true);
  p.run(`app.sessionHistoryLoaded=true;app.sessionRecords=${JSON.stringify([{
    session_id:"saved&session",identity:"STU-1",profile:{name:"<Saved>"},
    first_seen:"2026-11-03T08:00:00+00:00",last_seen:"2026-11-03T08:00:05+00:00",
    expired_at:"2026-11-03T08:15:05+00:00"}])};renderSessionHistory();`);
  const host = p.find("#sessions-history").innerHTML;
  const rows = p.find("#session-history-body").innerHTML;
  assert.match(host, /Completed sessions · saved/);
  assert.match(host, /Export completed CSV/);
  assert.match(host, /href="\/api\/sessions\.csv"/);
  assert.match(host, /filters apply only to completed summaries/);
  assert.match(rows, /saved&amp;session/);
  assert.match(rows, /&lt;Saved&gt;/);
  assert.match(rows, /Completed · saved/);
  assert.doesNotMatch(rows, /Active · saved/);
});

test("saved ENTERED survives reload and merges one RAM entry without hiding other activity", async () => {
  const p = page(true);
  const entry = {id:"visit-1", session_id:"visit-1", presence_session_id:"visit-1",
    identity:"<Alice>", profile:{name:"<Alice>"}, type:"authorized", event:"ENTERED",
    first_seen:"2026-11-12T08:00:00+00:00", time:"2026-11-12T08:00:00+00:00"};
  p.run(`app.view='sessions';app.state.events=${JSON.stringify([
    {...entry, id:"old-ram-id"}, {id:"visit-1", type:"unauthorized", event_type:"access_denied", time:entry.time},
    {id:"system", type:"system", message:"Camera connected", time:entry.time}
  ])};api=async()=>(${JSON.stringify({entered:[entry], sessions:[{...entry, end_reason:"shutdown"}]})});`);
  await p.run("refreshSessionEntries()");
  assert.equal(p.run("activityEvents().length"), 3);
  assert.equal(p.run("activityEvents().filter(isSessionEntry).length"), 1);
  let markup = p.find("#session-entered").innerHTML;
  assert.equal((markup.match(/class="session-entered-row"/g) || []).length, 1);
  assert.match(markup, /&lt;Alice&gt;/);
  assert.doesNotMatch(markup, /<Alice>|Completed/);
  assert.match(p.find("#events-table-body").innerHTML, /Access denied/);
  p.run("app.sessionEntries=[];app.state.events=[];");
  await p.run("refreshSessionEntries()");
  assert.equal(p.run("activityEvents().filter(isSessionEntry).length"), 1);
  markup = p.find("#session-entered").innerHTML;
  assert.equal((markup.match(/class="session-entered-row"/g) || []).length, 1);
  assert.match(markup, /ENTERED/);
});

test("completed Audit Log rows show estimated exit and duration separately from ENTERED", () => {
  const p = page(true);
  p.run(`app.sessionHistoryLoaded=true;app.sessionRecords=[{session_id:'visit-1',identity:'Alice',
    first_seen:'2026-11-12T08:00:00+00:00',last_seen:'2026-11-12T08:01:05+00:00',
    exit_time:'2026-11-12T08:01:05+00:00',duration_seconds:65,end_reason:'shutdown',
    expired_at:'2026-11-12T08:01:05+00:00'}];renderSessionHistory();`);
  assert.match(p.find("#sessions-history").innerHTML, /Exit time \(estimated\).*Duration/);
  const markup = p.find("#session-history-body").innerHTML;
  assert.match(markup, /1m 5s/);
  assert.match(markup, /Dashboard closed/);
  assert.match(markup, /Last verified sighting/);
  assert.doesNotMatch(markup, /ENTERED/);
});
