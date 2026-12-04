const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../src/chokepoint/web/app.js"), "utf8");

function page() {
  const elements = new Map();
  const find = (selector) => {
    if (!elements.has(selector)) elements.set(selector, {
      value: "", type: "text", dataset: {}, textContent: "", innerHTML: "", hidden: false,
      disabled: false, checked: false, open: false, addEventListener() {},
      querySelectorAll() { return []; },
      setAttribute() {}, removeAttribute(name) { delete this[name]; },
      classList: {toggle() {}, remove() {}, add() {}},
    });
    return elements.get(selector);
  };
  const context = vm.createContext({
    document: {hidden: false, querySelector: find, querySelectorAll: () => [], addEventListener() {}},
    window: {addEventListener() {}}, location: {hash: ""}, history: {replaceState() {}},
    FormData: class {}, console,
    fetch() { throw new Error("Lab frontend checks must not access the network"); },
  });
  vm.runInContext(source.replace(/\ninitialize\(\);\s*$/, "\n"), context);
  const run = (script) => vm.runInContext(script, context);
  const assign = (expression, value) => run(`${expression}=${JSON.stringify(value)};`);
  const value = (expression) => JSON.parse(run(`JSON.stringify(${expression})`));
  return {context, find, run, assign, value};
}

test("registration renders profile metadata and action IDs as escaped text", () => {
  const p = page();
  p.assign("app.people", [{
    identity: 'id/"<unsafe>&', student_id: '<img src=x onerror="bad">',
    name: '<script>name</script>', role: 'TA & "Lecturer"', lab_session: '<Lab A & B>',
    access_enabled: false, enrollment_ready: false, samples: 0,
  }]);
  p.run("renderPeople()");
  const markup = p.find("#people-grid").innerHTML;
  assert.match(markup, /&lt;script&gt;name&lt;\/script&gt;/);
  assert.match(markup, /&lt;img src=x onerror=&quot;bad&quot;&gt;/);
  assert.match(markup, /TA &amp; &quot;Lecturer&quot;/);
  assert.match(markup, /&lt;Lab A &amp; B&gt;/);
  assert.match(markup, /data-identity="id\/&quot;&lt;unsafe&gt;&amp;"/);
  assert.match(markup, /ACCESS REVOKED/);
  assert.match(markup, /Needs enrollment/);
  assert.doesNotMatch(markup, /<script|<img|onerror="/);
});

test("people search finds names, student IDs and sessions, with legacy identity fallback", () => {
  const p = page();
  p.assign("app.people", [
    {identity: "internal-a", student_id: "STU-42", name: "Alex Tan", role: "TA", lab_session: "Tuesday Lab", samples: 3},
    {identity: "internal-b", student_id: "STU-99", name: "Maya", role: "Student", lab_session: "Friday Lab", samples: 5},
    {identity: "Legacy Name", samples: 2},
  ]);
  for (const query of ["  ALEX  ", "stu-42", "TUESDAY"]) {
    p.find("#people-search").value = query;
    p.run("renderPeople()");
    assert.match(p.find("#people-grid").innerHTML, /Alex Tan/);
    assert.doesNotMatch(p.find("#people-grid").innerHTML, /Maya|Legacy Name/);
  }
  p.find("#people-search").value = "legacy";
  p.run("renderPeople()");
  assert.match(p.find("#people-grid").innerHTML, /Legacy Name/);
  assert.match(p.find("#people-grid").innerHTML, /Student/);
  assert.match(p.find("#people-grid").innerHTML, /No session assigned/);
  p.find("#people-search").value = "nobody";
  p.run("renderPeople()");
  assert.match(p.find("#people-grid").innerHTML, /No matching identities/);
});

test("a recognized but denied locked face never displays the authorized tracking badge", () => {
  const p = page();
  const markup = p.run("faceDecisionBadge({status:'UNAUTHORIZED',identity:'STU-42',display_name:'Alex',access_allowed:false,recognition_locked:true})");
  assert.match(markup, /review-badge unauthorized/);
  assert.match(markup, /Access denied/);
  assert.doesNotMatch(markup, /Verified|tracking|i-shield|review-badge authorized/);
});

test("body-only armed incidents stay unidentified and provide only available evidence links", () => {
  const p = page();
  const id = 'body/"<bad>?&';
  p.run("app.view='alerts';app.alertsLoaded=true;");
  p.assign("app.alerts", [{
    id, status: "UNIDENTIFIED", event_type: "after_hours_intrusion", identity: "UNVERIFIED-CANDIDATE",
    camera_name: '<camera & "north">', reason: '<human onerror="bad">',
    image_available: true, image_kind: "person_context", available_image_kinds: ["frame", 'frame" onclick="bad'],
    samples: 0, similarity: null, acknowledged: false,
  }]);
  p.run("renderAlerts()");
  const markup = p.find("#alerts-list").innerHTML;
  assert.match(markup, /After-hours human · review/);
  assert.match(markup, /Visible person for manual review/);
  assert.match(markup, /&lt;camera &amp; &quot;north&quot;&gt;/);
  assert.match(markup, /&lt;human onerror=&quot;bad&quot;&gt;/);
  assert.ok(markup.includes(`/api/alerts/${encodeURIComponent(id)}/image.jpg?kind=frame`));
  assert.match(markup, /Full CCTV frame/);
  assert.doesNotMatch(markup, /UNVERIFIED-CANDIDATE|Face snapshot|Verified|onclick="|<human|<camera/);
  assert.equal(p.find("#alerts-open").textContent, "1");
});

test("restricted-zone face and full-frame links safely encode alert IDs and reject unknown media kinds", () => {
  const p = page();
  const id = 'zone/"?frame=<x>';
  p.run("app.view='alerts';app.alertsLoaded=true;");
  p.assign("app.alerts", [{
    id, status: "UNAUTHORIZED", event_type: "restricted_zone", zone_name: '<Rack & "A">',
    image_available: false, available_image_kinds: ["face", "frame", "private_embedding"],
  }]);
  p.run("renderAlerts()");
  const markup = p.find("#alerts-list").innerHTML;
  assert.match(markup, /Restricted zone · review/);
  assert.match(markup, /&lt;Rack &amp; &quot;A&quot;&gt;/);
  assert.ok(markup.includes(`/api/alerts/${encodeURIComponent(id)}/image.jpg?kind=face`));
  assert.ok(markup.includes(`/api/alerts/${encodeURIComponent(id)}/image.jpg?kind=frame`));
  assert.doesNotMatch(markup, /private_embedding|<Rack/);
});

test("incident search values cannot inject additional query parameters", () => {
  const p = page();
  const query = {q: 'Alex & day=1999-01-01 /?<script>陈', day: "2026-11-02", event_type: "restricted_zone"};
  p.assign("app.alertQuery", query);
  const url = new URL(p.run("incidentPath()"), "http://127.0.0.1");
  assert.equal(url.pathname, "/api/alerts");
  assert.deepEqual([...url.searchParams.entries()], Object.entries(query));
  assert.match(url.search, /%26/);
  assert.match(url.search, /%3Cscript%3E/);
  p.assign("app.alertQuery", {q: "", day: "", event_type: ""});
  assert.equal(p.run("incidentPath()"), "/api/alerts");
});

test("an old incident request cannot replace results after search filters change", async () => {
  const p = page();
  p.run("app.view='alerts';app.alertsLoaded=true;app.alerts=[{id:'keep',status:'UNIDENTIFIED'}];app.alertQuery={q:'old'};globalThis.calls=[];api=(url)=>{calls.push(url);return new Promise(resolve=>{globalThis.release=resolve;});};");
  const pending = p.run("refreshRecords()");
  p.assign("app.alertQuery", {q: "new & session"});
  p.run("release({alerts:[{id:'stale',status:'UNAUTHORIZED'}],status:{queued:99}});");
  await pending;
  assert.deepEqual(p.value("calls"), ["/api/alerts?q=old"]);
  assert.deepEqual(p.value("app.alerts"), [{id: "keep", status: "UNIDENTIFIED"}]);
  assert.equal(p.value("app.alertStatus"), null);
  assert.equal(p.value("app.recordsLoading"), false);
  p.run("api=async(url)=>{calls.push(url);return {alerts:[{id:'fresh',status:'UNIDENTIFIED'}],status:{queued:1}};};");
  await p.run("refreshRecords()");
  assert.deepEqual(p.value("calls"), ["/api/alerts?q=old", "/api/alerts?q=new%20%26%20session"]);
  assert.equal(p.value("app.alerts[0].id"), "fresh");
});

test("Telegram setup exposes escaped variable names and configuration state, never secret values", () => {
  const p = page();
  p.assign("app.settings", {app: {supervision: {
    telegram_bot_token_env: '<TOKEN_ENV onerror="bad">', telegram_chat_id_env: "CHAT_ENV & <tag>",
  }}});
  p.assign("app.alertStatus", {
    delivery_mode: "telegram", telegram_configured: false,
    telegram_bot_token: "SECRET-BOT-TOKEN", telegram_chat_id: "PRIVATE-CHAT-ID",
  });
  p.run("renderWebhookStatus()");
  const markup = p.find("#alert-delivery-status").innerHTML;
  assert.match(markup, /Telegram not configured/);
  assert.match(markup, /&lt;TOKEN_ENV onerror=&quot;bad&quot;&gt;/);
  assert.match(markup, /CHAT_ENV &amp; &lt;tag&gt;/);
  assert.doesNotMatch(markup, /SECRET-BOT-TOKEN|PRIVATE-CHAT-ID|<TOKEN_ENV|<tag>|onerror="/);
  p.run("app.alertStatus.telegram_configured=true;renderWebhookStatus();");
  assert.match(p.find("#alert-delivery-status").innerHTML, /Telegram destination configured/);
  assert.doesNotMatch(p.find("#alert-delivery-status").innerHTML, /SECRET-BOT-TOKEN|PRIVATE-CHAT-ID/);
});
