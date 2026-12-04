const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../src/chokepoint/web/app.js"), "utf8");

function page(size = [640, 640]) {
  const elements = new Map();
  const element = () => ({
    value: "", type: "text", dataset: {}, textContent: "", innerHTML: "",
    disabled: false, addEventListener() {},
    classList: {toggle() {}, remove() {}, add() {}},
  });
  const find = (selector) => {
    if (!elements.has(selector)) elements.set(selector, element());
    return elements.get(selector);
  };
  const width = find('[data-setting="app.detector.input_size.0"]');
  const height = find('[data-setting="app.detector.input_size.1"]');
  [width, height].forEach((field, index) => {
    field.type = "number";
    field.value = String(size[index]);
    field.dataset.setting = `app.detector.input_size.${index}`;
  });
  const choice = find("[data-detector-size]");
  choice.querySelector = () => find("custom-option");
  const context = vm.createContext({
    document: {
      querySelector: find,
      querySelectorAll: (selector) => selector === "[data-setting]" ? [width, height] : [],
      addEventListener() {},
    },
    window: {addEventListener() {}},
    location: {hash: ""},
    console,
    FormData: class {},
    fetch() { throw new Error("Frontend tests must not access the network"); },
  });
  // Register the actual app and handlers without starting its server polling.
  assert.match(source, /\ninitialize\(\);\s*$/);
  vm.runInContext(source.replace(/\ninitialize\(\);\s*$/, "\n"), context);
  vm.runInContext(`
    app.settings = {app: {detector: {input_size: ${JSON.stringify(size)}}}};
    toast = () => {};
    refresh = async () => {};
  `, context);
  return {context, elements, width, height, choice};
}

function value(context, expression) {
  return JSON.parse(vm.runInContext(`JSON.stringify(${expression})`, context));
}

async function savedDimensions(current) {
  vm.runInContext(`
    app.settingsDirty = true;
    api = async (url, options) => {
      globalThis.submitted = {url, settings: JSON.parse(options.body)};
      return {settings: submitted.settings};
    };
    renderSettings = () => {};
  `, current.context);
  await vm.runInContext("saveSettings({preventDefault() {}})", current.context);
  return value(current.context, "submitted.settings.app.detector.input_size");
}

test("rendering preserves a saved custom rectangle without changing settings", () => {
  const current = page([576, 352]);
  vm.runInContext("renderSettings()", current.context);
  const html = current.elements.get("#settings-sections").innerHTML;
  assert.match(html, /value="custom" selected>Custom · 576 × 352/);
  assert.match(html, /data-setting="app.detector.input_size.0"[^>]*value="576"/);
  assert.match(html, /data-setting="app.detector.input_size.1"[^>]*value="352"/);
  assert.deepEqual(value(current.context, "app.settings.app.detector.input_size"), [576, 352]);
  assert.equal(value(current.context, "app.settingsDirty"), false);
  const selector = html.match(/<select data-detector-size[^>]*>/)[0];
  assert.doesNotMatch(selector, /data-setting=/);
});

for (const dimensions of [[640, 640], [640, 384], [480, 480], [512, 288], [416, 256], [320, 320]]) {
  test(`${dimensions.join(" × ")} choice saves independent width and height`, async () => {
    const current = page([576, 352]);
    vm.runInContext(`chooseDetectorSize("${dimensions.join("x")}")`, current.context);
    assert.equal(current.choice.value, dimensions.join("x"));
    assert.deepEqual(value(current.context, "app.settings.app.detector.input_size"), [576, 352]);
    assert.deepEqual(await savedDimensions(current), dimensions);
  });
}

test("manual rectangular input round-trips through the Custom choice", async () => {
  const current = page();
  current.width.value = "608";
  current.height.value = "352";
  vm.runInContext("syncDetectorSizeChoice()", current.context);
  assert.equal(current.choice.value, "custom");
  assert.equal(current.elements.get("custom-option").textContent, "Custom · 608 × 352");
  assert.deepEqual(await savedDimensions(current), [608, 352]);
});

for (const preset of ["balanced", "accuracy"]) {
  test(`${preset} preset still selects the 640 × 640 default in the form only`, () => {
    const current = page([576, 352]);
    vm.runInContext(`applyPreset("${preset}")`, current.context);
    assert.equal(Number(current.width.value), 640);
    assert.equal(Number(current.height.value), 640);
    assert.equal(current.choice.value, "640x640");
    assert.deepEqual(value(current.context, "app.settings.app.detector.input_size"), [576, 352]);
  });
}

for (const change of ["capacity", "mixed", "unchanged", "rejected"]) {
  test(`${change} settings preserve the appropriate restart flow and server authority`, async () => {
    const current = page();
    const capacity = {type: "number", value: change === "rejected" ? "1" : change === "unchanged" ? "4" : "10", dataset: {setting: "runtime.max_active_cameras"}};
    const rate = {type: "number", value: change === "mixed" ? "24" : "30", dataset: {setting: "runtime.target_fps"}};
    current.context.document.querySelectorAll = (selector) => selector === "[data-setting]"
      ? [current.width, current.height, capacity, rate] : [];
    vm.runInContext(`
      app.settings.runtime = {max_active_cameras: 4, target_fps: 30};
      app.settingsDirty = true;
      app.state.cameras = [{id: "running-camera", status: "running"}];
      globalThis.confirmations = 0;
      globalThis.notices = [];
      confirmAction = async () => { confirmations++; return true; };
      toast = (message, error) => notices.push({message, error: Boolean(error)});
      renderSettings = () => {};
      api = async (url, options) => {
        globalThis.submitted = {url, settings: JSON.parse(options.body)};
        if (${change === "rejected"}) throw new Error("Cannot lower limit below active cameras");
        return {settings: submitted.settings, restarted: [], errors: []};
      };
    `, current.context);
    await vm.runInContext("saveSettings({preventDefault() {}})", current.context);
    const hot = change === "capacity" || change === "rejected";
    assert.equal(value(current.context, "confirmations"), hot ? 0 : 1);
    assert.equal(value(current.context, "submitted.url"), `/api/settings?restart=${!hot}`);
    if (change === "capacity") {
      assert.deepEqual(value(current.context, "notices"), [{message: "Camera limit updated.", error: false}]);
      assert.equal(value(current.context, "app.settings.runtime.max_active_cameras"), 10);
    }
    if (change === "rejected") {
      assert.equal(value(current.context, "app.settings.runtime.max_active_cameras"), 4);
      assert.equal(value(current.context, "notices[0].error"), true);
    }
  });
}
