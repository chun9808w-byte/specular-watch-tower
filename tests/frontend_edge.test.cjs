const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../src/chokepoint/web/app.js"), "utf8");

function page(settings) {
  const nodes = new Map();
  const fields = [];
  const element = () => ({value:"", type:"text", dataset:{}, textContent:"", innerHTML:"",
    hidden:false, disabled:false, checked:false, addEventListener() {},
    querySelector() { return null; }, querySelectorAll() { return []; },
    classList:{toggle() {}, remove() {}, add() {}}, focus() {}});
  const find = (selector) => {
    if (!nodes.has(selector)) nodes.set(selector, element());
    return nodes.get(selector);
  };
  const add = (key, value) => {
    if (Array.isArray(value)) return value.forEach((child, index) => add(`${key}.${index}`, child));
    if (value && typeof value === "object") return Object.entries(value).forEach(([part, child]) => add(key ? `${key}.${part}` : part, child));
    const field = element();
    field.dataset.setting = key;
    field.type = typeof value === "boolean" ? "checkbox" : typeof value === "number" ? "number" : "text";
    field.value = String(value);
    field.checked = value === true;
    fields.push(field);
    nodes.set(`[data-setting="${key}"]`, field);
  };
  add("", settings);
  const choice = find("[data-detector-size]");
  choice.querySelector = () => find("custom-detector-option");
  const context = vm.createContext({
    document:{querySelector:find, querySelectorAll:selector => selector === "[data-setting]" ? fields : [], addEventListener() {}},
    window:{addEventListener() {}}, location:{hash:""}, console, FormData:class {},
    fetch() { throw new Error("Frontend tests must not access the network"); },
  });
  vm.runInContext(source.replace(/\ninitialize\(\);\s*$/, "\n"), context);
  const run = code => vm.runInContext(code, context);
  run(`app.settings=${JSON.stringify(settings)}; toast=()=>{};`);
  const value = expression => JSON.parse(run(`JSON.stringify(${expression})`));
  return {run,value,find,context,fields};
}

function settings(motion = true) {
  return {runtime:{target_fps:24,preview_fps:30,preview_width:960,jpeg_quality:80},
    app:{detector:{path:"models/custom-detector.onnx",input_size:[576,352]},
      recognition:{path:"models/custom-recognizer.onnx",gallery:"data/current.npz",family:"arcface"},
      ...(motion ? {motion:{enabled:false,width:320,pixel_threshold:20,min_changed_fraction:.01,
        check_interval_seconds:1,hold_seconds:1,warmup_frames:3}} : {})}};
}

test("low-power preset stages 4 AI FPS and a 24 FPS preview limit without changing saved settings or models", () => {
  const original = settings();
  const p = page(original);
  p.run("renderSettings()");
  assert.equal(p.value("app.settings.runtime.target_fps"), 24);
  p.run("applyPreset('power4')");
  const staged = p.value("readSettingsForm()");
  assert.equal(staged.runtime.target_fps, 4);
  assert.equal(staged.runtime.preview_fps, 24);
  assert.equal(staged.runtime.preview_width, 960);
  assert.equal(staged.app.motion.enabled, true);
  assert.equal(typeof staged.app.motion.enabled, "boolean");
  assert.deepEqual(staged.app.detector, original.app.detector);
  assert.deepEqual(staged.app.recognition, original.app.recognition);
  assert.deepEqual(p.value("app.settings"), original);
  assert.equal(p.value("app.settingsDirty"), true);
});

test("older backends never gain unsupported motion keys from the low-power preset", () => {
  const p = page(settings(false));
  p.run("renderSettings();applyPreset('power4')");
  assert.doesNotMatch(p.find("#settings-sections").innerHTML, /data-setting="app.motion\./);
  assert.equal(p.value("Object.hasOwn(readSettingsForm().app,'motion')"), false);
  assert.equal(p.value("readSettingsForm().runtime.target_fps"), 4);
});

test("supported motion controls remain unique, collapsed, and preserve serialized values", () => {
  const original = settings();
  const p = page(original);
  p.run("renderSettings()");
  const markup = p.find("#settings-sections").innerHTML;
  assert.match(markup, /<details[^>]*data-settings-group="motion">/);
  const paths = [...markup.matchAll(/data-setting="(app.motion\.[^"]+)"/g)].map(match => match[1]);
  assert.equal(paths.length, 7);
  assert.equal(new Set(paths).size, 7);
  assert.deepEqual(p.value("readSettingsForm()"), original);
});

const profiles = [
  {id:"standard",label:"Standard",available:true,detector_path:"models/det_10g.onnx",
    recognizer_path:"models/w600k_r50.onnx",gallery_path:"data/gallery.npz",family:"arcface"},
  {id:"fast-detection",label:"Faster detection",available:true,detector_path:"models/scrfd_2.5g_bnkps.onnx"},
  {id:"edge",label:"Lightweight recognition",available:true,detector_path:"models/scrfd_2.5g_bnkps.onnx",
    recognizer_path:"models/w600k_mbf.onnx",gallery_path:"data/gallery_mbf.npz",family:"arcface",
    re_enrollment_required:true},
];

test("faster detection preserves enrollment and stages no frame-rate or recognizer change", () => {
  const original = settings();
  const p = page(original);
  p.run(`app.modelProfiles=${JSON.stringify(profiles)};applyModelProfile('fast-detection')`);
  const staged = p.value("readSettingsForm()");
  assert.equal(staged.app.detector.path, profiles[1].detector_path);
  assert.deepEqual(staged.app.recognition, original.app.recognition);
  assert.deepEqual(staged.app.detector.input_size, original.app.detector.input_size);
  assert.equal(staged.runtime.target_fps, 24);
  assert.equal(p.find("[data-model-profile-notice]").hidden, true);
  assert.deepEqual(p.value("app.settings"), original);
});

test("MobileFaceNet stages a separate gallery and warns before any settings are saved", () => {
  const original = settings();
  const p = page(original);
  p.run(`app.modelProfiles=${JSON.stringify(profiles)};applyModelProfile('edge')`);
  const staged = p.value("readSettingsForm()");
  assert.equal(staged.app.detector.path, profiles[2].detector_path);
  assert.equal(staged.app.recognition.path, "models/w600k_mbf.onnx");
  assert.equal(staged.app.recognition.gallery, "data/gallery_mbf.npz");
  assert.notEqual(staged.app.recognition.gallery, original.app.recognition.gallery);
  assert.equal(p.find("[data-model-profile-notice]").hidden, false);
  assert.match(p.find("[data-model-profile-notice]").textContent, /enroll face references.*separate gallery/);
  assert.match(p.find("[data-model-profile-notice]").textContent, /embeddings cannot be transferred/);
  assert.equal(p.find("[data-model-profile]").value, "edge");
  assert.deepEqual(p.value("app.settings"), original);
});

test("unavailable profiles cannot change paths and custom paths survive rendering", () => {
  const original = settings();
  const p = page(original);
  const unavailable = profiles.map(profile => ({...profile,available:false}));
  p.run(`app.modelProfiles=${JSON.stringify(unavailable)};renderSettings();applyModelProfile('edge')`);
  assert.deepEqual(p.value("readSettingsForm()"), original);
  assert.equal(p.find("[data-model-profile]").value, "custom");
  const markup = p.find("#settings-sections").innerHTML;
  assert.match(markup, /value="custom">Keep current \/ custom models/);
  assert.match(markup, /value="edge" disabled/);
  assert.match(markup, /value="models\/custom-recognizer.onnx"/);
  assert.deepEqual(p.value("app.settings"), original);
});

test("profile labels are escaped and malformed or unknown profile IDs are ignored", () => {
  const p = page(settings());
  const label = '<svg onload="bad">';
  p.run(`app.modelProfiles=modelProfilesFromResponse({profiles:${JSON.stringify([
    {...profiles[2],label}, {id:"unknown",label:"Bad",detector_path:"other.onnx",available:true},
    {...profiles[0],detector_path:123}, null,
  ])}})`);
  assert.equal(p.value("app.modelProfiles.length"), 1);
  assert.match(p.run("modelProfileMarkup()"), /&lt;svg onload=&quot;bad&quot;&gt;/);
  assert.doesNotMatch(p.run("modelProfileMarkup()"), /<svg onload/);
});

test("quiet skips are reported separately from actual AI FPS", () => {
  const p = page(settings());
  p.run(`app.state.cameras=[{name:'Quiet camera',status:'running',source_fps:30,fps:24,
    inference_fps:1,preview_fps:24,motion_skipped_frames:120,motion_reason:'quiet <scene>'}];
    renderPerformanceDiagnostics()`);
  assert.match(p.find("#performance-summary-body").innerHTML, /processing-rate">1.0<\/td>/);
  assert.match(p.find("#performance-camera-body").innerHTML, /120<small>quiet &lt;scene&gt;/);
  assert.doesNotMatch(p.find("#performance-camera-body").innerHTML, /quiet <scene>/);
});

test("batch statistics show actual combined model calls instead of claiming every request is a batch", () => {
  const p = page(settings());
  p.run(`app.state.runtime.batching={enabled:true,face:{batches:3,frames:9,max_batch_size_seen:4},
    body:{batches:2,frames:5,max_batch_size_seen:3}};renderAccelerationStatus()`);
  assert.equal(p.find("[data-batching-status]").textContent, "14 frames in 5 model calls · largest batch 4.");
  p.run("app.state.runtime.batching.enabled=false;renderAccelerationStatus()");
  assert.equal(p.find("[data-batching-status]").textContent, "GPU batching is off.");
});

test("a CPU override arriving after settings updates only the device control", () => {
  const original = settings();
  original.app.device = "cuda";
  const p = page(original);
  p.run("renderSettings()");
  p.find('[data-setting="runtime.target_fps"]').value = "17";
  p.run("app.state.runtime.device_override='cpu';renderRuntimeDeviceOverride()");
  assert.equal(p.find('[data-setting="app.device"]').value, "cpu");
  assert.equal(p.value("readSettingsForm().runtime.target_fps"), 17);
  p.run("app.state.runtime.device_override=null;renderRuntimeDeviceOverride()");
  assert.equal(p.find('[data-setting="app.device"]').disabled, false);
  assert.equal(p.find('[data-setting="app.device"]').value, "cuda");
  assert.match(p.find("#runtime-device-note").textContent, /Choose a processing device/);
});

test("retired TensorRT options stay hidden even with an older backend payload", () => {
  const original = settings();
  original.app.device = "tensorrt";
  original.app.tensorrt = {fp16:true,workspace_mb:768,cache_path:"runs/cache",builder_optimization_level:1,timing_cache:true};
  original.runtime.batching_enabled = false;
  original.runtime.max_batch_size = 4;
  original.runtime.batch_wait_ms = 5;
  const p = page(original);
  p.run("app.state.runtime={device_override:'cpu',available_providers:['CPUExecutionProvider','TensorrtExecutionProvider']};renderSettings()");
  const markup = p.find("#settings-sections").innerHTML;
  assert.doesNotMatch(markup, /data-setting="app.tensorrt\.|value="tensorrt"|data-settings-group="tensorrt"/);
  assert.match(markup, /<option value="cpu" selected>CPU/);
  assert.match(markup, /<option value="cuda" disabled>/);
  assert.match(markup, /data-settings-group="batching"/);
  assert.equal(p.value("processingDeviceAvailable('tensorrt')"), false);
  assert.deepEqual(p.value("app.settings"), original);
});

test("legacy auto runtime renders the CPU default", () => {
  const original = settings(); original.app.device = "auto";
  const p = page(original);
  p.run("app.state.runtime={device_override:'auto'};renderSettings()");
  assert.equal(p.find('[data-setting="app.device"]').value, "cpu");
  assert.doesNotMatch(p.find("#settings-sections").innerHTML, /<option value="auto"/);
});

const gpuRuntime = {device_override:"cuda",requested_device:"cuda",configured_device:"cpu",
  available_providers:["CPUExecutionProvider","CUDAExecutionProvider","TensorrtExecutionProvider"]};

test("device choices unlock after cameras stop and preserve staged CPU selection", () => {
  const original = settings(); original.app.device = "cuda";
  const p = page(original);
  p.run(`app.state.runtime=${JSON.stringify(gpuRuntime)};app.state.cameras=[{status:'running'}];renderSettings()`);
  const field = p.find('[data-setting="app.device"]');
  assert.equal(field.disabled, true);
  p.run("app.state.cameras[0].status='stopped';renderRuntimeDeviceOverride()");
  assert.equal(field.disabled, false);
  field.value = "cpu";
  p.run("renderRuntimeDeviceOverride()");
  assert.equal(p.value("pendingProcessingDevice()"), "cpu");
});

test("explicit CPU selection sends the device query", async () => {
  const original = settings(); original.app.device = "cuda";
  const p = page(original);
  p.run(`app.state.runtime=${JSON.stringify(gpuRuntime)};renderSettings();
    refresh=async()=>{};api=async(url,options)=>{globalThis.submitted={url,settings:JSON.parse(options.body)};return {settings:submitted.settings}}`);
  p.find('[data-setting="app.device"]').value = "cpu";
  p.run("markSettingsDirty()");
  await p.run("saveSettings({preventDefault(){}})");
  assert.equal(p.value("submitted.url"), "/api/settings?restart=false&device=cpu");
  assert.equal(p.value("submitted.settings.app.device"), "cpu");
});

test("CPU preset stages a small body-first pipeline and a smooth independent preview", () => {
  const original = settings();
  Object.assign(original.runtime, {max_active_cameras:10,inference_stride:1,batching_enabled:true});
  original.app.device = "cuda";
  original.app.body = {enabled:false,input_size:[640,640]};
  original.app.quality = {min_face_size:64,min_detection_score:.5};
  Object.assign(original.app.recognition, {margin:.08,confirm_matches:2});
  original.app.detector.score_threshold = .1;
  const p = page(original);
  p.run("renderSettings();applyPreset('low')");
  const staged = p.value("readSettingsForm()");
  assert.equal(staged.app.device, "cpu");
  assert.equal(staged.runtime.max_active_cameras, 1);
  assert.equal(staged.runtime.target_fps, 20);
  assert.equal(staged.runtime.preview_fps, 20);
  assert.equal(staged.runtime.inference_stride, 3);
  assert.equal(staged.runtime.batching_enabled, false);
  assert.equal(staged.app.motion.enabled, false);
  assert.deepEqual(staged.app.detector.input_size, [416,416]);
  assert.deepEqual(staged.app.body.input_size, [416,416]);
  assert.equal(staged.app.body.enabled, true);
  assert.equal(staged.app.detector.path, "models/scrfd_2.5g_bnkps.onnx");
  assert.equal(staged.app.recognition.path, "models/w600k_mbf.onnx");
  assert.equal(staged.app.quality.min_face_size, 40);
  assert.equal(staged.app.recognition.margin, .06);
  assert.equal(staged.app.recognition.confirm_matches, 3);
  assert.deepEqual(p.value("app.settings"), original);
});

for (const override of [null,"cuda"]) {
  test(`unrelated saves omit the device query and preserve the preference with override ${override}`, async () => {
    const original = settings();
    original.app.device = "tensorrt";
    const p = page(original);
    p.run(`app.state.runtime=${JSON.stringify({...gpuRuntime,device_override:override,requested_device:override||"tensorrt"})};renderSettings();
      refresh=async()=>{};api=async(url,options)=>{globalThis.submitted={url,settings:JSON.parse(options.body)};return {settings:submitted.settings}}`);
    p.find('[data-setting="runtime.target_fps"]').value = "19";
    p.run("markSettingsDirty()");
    await p.run("saveSettings({preventDefault(){}})");
    assert.equal(p.value("submitted.url"), "/api/settings?restart=false");
    assert.equal(p.value("submitted.settings.app.device"), "tensorrt");
    assert.equal(p.value("submitted.settings.runtime.target_fps"), 19);
  });
}
