const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../src/chokepoint/web/app.js"), "utf8")
  .replace(/\ninitialize\(\);\s*$/, "\n");
const tick = () => new Promise((resolve) => setImmediate(resolve));
const response = (value = {}) => ({ok: true, status: 200, async json() { return value; },
  headers: {get() { return null; }}, async blob() { return {type: "image/jpeg"}; }});

function element() {
  return {value: "", type: "text", dataset: {}, textContent: "", innerHTML: "", hidden: false,
    disabled: false, checked: false, open: false, attributes: {}, addEventListener() {},
    querySelector() { return null; }, querySelectorAll() { return []; },
    setAttribute(name, value) { this.attributes[name] = value; },
    getAttribute(name) { return this.attributes[name]; },
    removeAttribute(name) { delete this.attributes[name]; },
    classList: {toggle() {}, remove() {}, add() {}},
  };
}

function page() {
  const elements = new Map(), timers = new Map(), created = [], revoked = [];
  const find = (selector) => {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  };
  let timerID = 0;
  const context = vm.createContext({
    document: {hidden: false, querySelector: find, querySelectorAll: () => [], addEventListener() {}},
    window: {addEventListener() {}}, location: {hash: ""}, history: {replaceState() {}},
    AbortController, FormData: class {}, console, testNow: 100000,
    setTimeout(fn, delay) { const id = ++timerID; timers.set(id, {fn, due: context.testNow + delay}); return id; },
    clearTimeout(id) { timers.delete(id); },
    URL: {createObjectURL() { const url = `blob:preview-${created.length}`; created.push(url); return url; },
      revokeObjectURL(url) { revoked.push(url); }},
    fetch() { throw new Error("Inject a fake transport; these checks never use the network"); },
  });
  vm.runInContext(source, context);
  const run = (code) => vm.runInContext(code, context);
  run("Date.now=()=>globalThis.testNow; globalThis.messages=[]; toast=(message)=>messages.push(message);");
  const advance = async (ms) => {
    context.testNow += ms;
    for (const [id, timer] of [...timers]) {
      if (timer.due <= context.testNow) { timers.delete(id); timer.fn(); }
    }
    await tick();
  };
  const value = (code) => JSON.parse(run(`JSON.stringify(${code})`));
  return {context, timers, created, revoked, find, run, value, advance};
}

test("preview scheduler honors the 20 FPS setting without a 33 ms polling cap", async () => {
  const p = page();
  p.run("app.settings={runtime:{preview_fps:20}};globalThis.previewCalls=0;refreshPreviews=()=>previewCalls++;schedulePreviewRefresh()");
  assert.equal(p.value("previewCalls"), 1);
  assert.equal(p.value("previewRefreshDelay()"), 50);
  await p.advance(49);
  assert.equal(p.value("previewCalls"), 1);
  await p.advance(1);
  assert.equal(p.value("previewCalls"), 2);
  p.run("app.settings.runtime.preview_fps=10");
  await p.advance(50);
  assert.equal(p.value("previewCalls"), 3);
  await p.advance(99);
  assert.equal(p.value("previewCalls"), 3);
  await p.advance(1);
  assert.equal(p.value("previewCalls"), 4);
});

test("a hung poll expires, releases its guard, backs off, and recovers without overlapping polls", async () => {
  const p = page();
  const requests = [];
  p.context.fetch = (url, options) => { requests.push({url, signal: options.signal}); return new Promise(() => {}); };
  p.run("app.settings={};renderState=()=>renderBanner();refreshRecords=async()=>{};");
  const pending = p.run("refresh()");
  await p.run("refresh()");
  assert.equal(requests.length, 2);
  assert.equal(p.run("app.polling"), true);
  await p.advance(5000); await pending;
  assert.equal(p.run("app.polling"), false);
  assert.equal(p.run("app.connected"), false);
  assert.ok(requests.every((request) => request.signal.aborted));
  assert.match(p.find("#system-banner").innerHTML, /did not respond in time/);
  await p.run("refresh()");
  assert.equal(requests.length, 2, "failed polling must back off instead of hammering the server");
  p.context.fetch = async (url) => response(url === "/api/state" ? {runtime: {models_ready: true}, cameras: []} : {people: []});
  await p.advance(2000); await p.run("refresh()");
  assert.equal(p.run("app.connected"), true);
  assert.equal(p.run("app.pollFailures"), 0);
  assert.equal(p.find("#system-banner").hidden, true);
  assert.equal(p.timers.size, 0);
});

test("the JSON deadline also covers a body that never completes", async () => {
  const p = page();
  let signal;
  p.context.fetch = async (_url, options) => { signal = options.signal; return {...response(), json: () => new Promise(() => {})}; };
  const pending = p.run("api('/api/state')");
  const rejected = assert.rejects(pending, (error) => error.code === "REQUEST_TIMEOUT");
  await tick(); await p.advance(5000); await rejected;
  assert.equal(signal.aborted, true);
  assert.equal(p.timers.size, 0);
});

test("camera mutations time out visibly and release buttons without automatic POST retries", async () => {
  const p = page();
  const calls = [];
  p.context.fetch = (url, options) => { calls.push({url, options}); return new Promise(() => {}); };
  p.context.button = {disabled: false, dataset: {}, closest: () => ({dataset: {camera: "camera/one"}})};
  p.run("app.state.cameras=[{id:'camera/one',status:'stopped'}];");
  const pending = p.run("performAction('start-camera',button)");
  assert.equal(p.context.button.disabled, true);
  await p.advance(30000); await pending;
  assert.equal(p.context.button.disabled, false);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].options.method, "POST");
  assert.match(p.value("messages")[0], /may still finish.*check its status/);
});

test("successful and HTTP error responses clear deadlines and preserve validation details", async () => {
  const p = page();
  p.context.fetch = async () => response({ok: true});
  assert.equal((await p.run("api('/api/state')")).ok, true);
  assert.equal(p.timers.size, 0);
  p.context.fetch = async () => ({...response(), ok: false, status: 422,
    async json() { return {detail: [{loc: ["body", "source"], msg: "Invalid source"}]}; }});
  await assert.rejects(p.run("api('/api/cameras',{method:'POST',body:'{}'})"),
    (error) => error.status === 422 && error.message === "source: Invalid source" && Array.isArray(error.details));
  assert.equal(p.timers.size, 0);
});

test("an already cancelled request never reaches the transport", async () => {
  const p = page();
  let calls = 0;
  p.context.fetch = async () => { calls++; return response(); };
  p.run("globalThis.cancelled=new AbortController();cancelled.abort();");
  await assert.rejects(p.run("api('/api/state',{signal:cancelled.signal})"), /cancelled/);
  assert.equal(calls, 0);
  assert.equal(p.timers.size, 0);
});

function cameraPage() {
  const p = page(), image = element(), media = element(), empty = element(), detail = element(), heading = element();
  const status = element(), statusText = element(), svg = element();
  Object.defineProperty(image, "src", {get() { return this.attributes.src; }, set(value) { this.attributes.src = value; }});
  empty.querySelector = (selector) => selector === "span" ? detail : selector === "strong" ? heading : null;
  status.querySelector = (selector) => selector === "span" ? statusText : null;
  const parts = {img: image, ".camera-media": media, ".preview-empty": empty,
    ".camera-overlay": svg, ".camera-status": status};
  const card = {dataset: {camera: "one", grid: "camera-grid", epoch: "0", previewActive: "true"},
    isConnected: true, _previewGeneration: 1, querySelector(selector) { return parts[selector] ||= element(); }};
  media.hidden = image.hidden = svg.hidden = true;
  p.context.card = card; p.context.image = image;
  p.find("#camera-grid").querySelectorAll = (selector) => selector === ".camera-card" ? [card] : [];
  p.run("app.view='cameras';app.connected=true;app.settings={runtime:{preview_fps:30}};");
  p.context.window.previewOverlays = {decodeHeader: () => null, isNewer: () => true, draw() {}, clear() { svg.hidden = true; }};
  return {...p, card, image, empty, heading, detail, parts};
}

test("a hung preview releases loading, throttles retries, and discards a late image", async () => {
  const p = cameraPage(), requests = [];
  p.context.fetch = (_url, options) => new Promise((resolve) => requests.push({resolve, signal: options.signal}));
  p.run("refreshPreviews()");
  assert.equal(p.image.dataset.loading, "true");
  await p.advance(3000);
  assert.equal(p.image.dataset.loading, "");
  assert.equal(requests[0].signal.aborted, true);
  assert.match(p.detail.textContent, /Preview unavailable.*Retrying/);
  p.run("refreshPreviews()"); assert.equal(requests.length, 1);
  await p.advance(1000); p.run("refreshPreviews()"); assert.equal(requests.length, 2);
  requests[0].resolve(response()); await tick();
  assert.equal(p.created.length, 0, "the timed-out frame must not repaint a newer request");
  p.run("clearCardPreview(card)"); await tick();
  assert.equal(p.timers.size, 0);
});

test("a preview that never decodes releases its object URL and permits a later retry", async () => {
  const p = cameraPage();
  p.context.fetch = async () => response();
  p.run("refreshPreviews()"); await tick();
  assert.equal(p.created.length, 1);
  assert.equal(p.image.dataset.loading, "true");
  await p.advance(3000);
  assert.equal(p.image.dataset.loading, "");
  assert.equal(p.image.src, undefined);
  assert.deepEqual(p.revoked, p.created);
  assert.match(p.detail.textContent, /Preview timed out/);
  assert.equal(p.timers.size, 0);
});

test("model preparation shows elapsed progress instead of a source connection message", () => {
  const p = cameraPage();
  p.run("app.state={cameras:[{id:'one',name:'Camera',status:'starting'}],runtime:{models_ready:true,model_initialization:{state:'preparing',stage:'recognizer',elapsed_seconds:125,message:'Preparing engines. Stop the camera to cancel.'}}};gridMaps.set('camera-grid',new Map([['one',card]]));gridMaps.set('overview-camera-grid',new Map([['one',card]]));renderCameraGrids();renderBanner();");
  assert.equal(p.heading.textContent, "Preparing AI models");
  assert.match(p.detail.textContent, /Face recognizer.*125 s.*Stop to cancel/);
  assert.equal(p.parts[".camera-toggle"].disabled, false);
  assert.match(p.find("#system-banner").innerHTML, /Preparing AI models.*125 s/);
  p.run("app.state.cameras[0].status='stopping';renderCameraGrids();");
  assert.equal(p.heading.textContent, "Stopping camera");
});

test("startup messages are escaped and disappear after models become ready", () => {
  const p = page();
  p.run("app.connected=true;app.state.runtime={models_ready:true,model_initialization:{state:'loading',stage:'unknown',elapsed_seconds:-1,message:'<img src=x onerror=bad>'}};renderBanner();");
  assert.match(p.find("#system-banner").innerHTML, /Loading AI models.*Model setup.*0 s.*&lt;img/);
  assert.doesNotMatch(p.find("#system-banner").innerHTML, /<img/);
  p.run("app.state.runtime.model_initialization.state='ready';renderBanner();");
  assert.equal(p.find("#system-banner").hidden, true);
});

test("TensorRT compilation progress identifies the engine build and keeps elapsed time visible", () => {
  const p = page();
  p.run("app.connected=true;app.state.runtime={models_ready:true,model_initialization:{state:'preparing',stage:'detector',elapsed_seconds:78,message:'Building engines. Stop the camera to cancel.'}};renderBanner();");
  assert.match(p.find("#system-banner").innerHTML, /Face detector.*78 s.*Stop the camera to cancel/);
});
