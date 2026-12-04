const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../src/chokepoint/web/app.js'), 'utf8');
function page() {
  const elements = new Map();
  const get = (selector) => {
    if (!elements.has(selector)) elements.set(selector, {value:'', checked:false, disabled:false, textContent:'', hidden:false,
      addEventListener() {}, querySelectorAll() { return []; }, classList: {toggle() {}, add() {}, remove() {}}});
    return elements.get(selector);
  };
  const commands = ['up','down','left','right','home','probe'].map((command) => ({dataset:{ptzCommand:command}, disabled:false}));
  const calls = [];
  const ctx = vm.createContext({document:{querySelector:get,querySelectorAll: (sel) => sel === '[data-ptz-command]' ? commands : [],addEventListener() {}},
    window:{addEventListener() {}},location:{hash:''},history:{replaceState() {}},console,FormData:class {},
    setTimeout() { return 1; }, clearTimeout() {}, fetch() { throw new Error('unexpected network request'); }});
  vm.runInContext(source.replace(/\ninitialize\(\);\s*$/, '\n'), ctx);
  ctx.calls = calls;
  vm.runInContext(`openDialog=()=>{}; api=async (url, options={}) => { calls.push({url, options}); return globalThis.nextResult; };`, ctx);
  return {ctx,get,commands,calls,run:(code)=>vm.runInContext(code,ctx)};
}

test('PTZ loads disabled by default without exposing credentials, then saves per-camera settings', async () => {
  const p = page();
  p.ctx.nextResult = {config:{},status:{enabled:false, password:'secret'}};
  await p.run("openPtz({id:'cam/1',name:'Door'})");
  assert.equal(p.calls[0].url, '/api/cameras/cam%2F1/ptz');
  assert.equal(p.get('#ptz-enabled').checked, false);
  assert.equal(p.get('#ptz-auto').checked, false);
  assert.equal(p.get('#ptz-home-preset').value, '1');
  assert.ok(p.commands.every(button => button.disabled));
  assert.doesNotMatch(p.get('#ptz-status').textContent, /secret/);
  p.get('#ptz-enabled').checked = true;
  p.get('#ptz-auto').checked = true;
  p.get('#ptz-home-preset').value = '2';
  p.ctx.nextResult = {status:{enabled:true,connected:true}};
  await p.run('savePtz({preventDefault(){}})');
  assert.deepEqual(JSON.parse(p.calls[1].options.body), {enabled:true,auto_tracking:true,home_preset_id:'2'});
  assert.equal(p.calls[1].options.method, 'PUT');
  assert.equal(p.get('#ptz-status').textContent, 'Camera connected.');
  assert.ok(p.commands.every(button => !button.disabled));
});

test('PTZ manual commands require saved enabled settings and reject arbitrary commands', async () => {
  const p = page();
  p.ctx.nextResult = {config:{enabled:true,auto_tracking:false,home_preset_id:'1'},status:{enabled:true,connected:true}};
  await p.run("openPtz({id:'one',name:'Door'})");
  p.get('#ptz-home-preset').value = '2';
  await p.run("sendPtzCommand('left')");
  assert.equal(p.calls.length, 1);
  p.get('#ptz-home-preset').value = '1';
  await p.run("sendPtzCommand('invalid')");
  assert.equal(p.calls.length, 1);
  p.ctx.nextResult = {accepted:true};
  await p.run("sendPtzCommand('left')");
  assert.equal(p.calls[1].url, '/api/cameras/one/ptz/command');
  assert.deepEqual(JSON.parse(p.calls[1].options.body), {command:'left'});
  assert.equal(p.get('#ptz-status').textContent, 'Camera command queued.');
});

test('PTZ reports an unaccepted command instead of claiming it was queued', async () => {
  const p = page();
  p.ctx.nextResult = {config:{enabled:true,auto_tracking:false,home_preset_id:'1'},status:{enabled:true}};
  await p.run("openPtz({id:'one',name:'Door'})");
  p.ctx.nextResult = {accepted:false};
  await p.run("sendPtzCommand('right')");
  assert.match(p.get('#ptz-error').textContent, /failed/);
  assert.notEqual(p.get('#ptz-status').textContent, 'Camera command queued.');
});

test('PTZ errors do not display a backend error containing camera credentials', async () => {
  const p = page();
  p.run("api=async()=>{throw new Error('rtsp://name:secret@camera')}");
  await p.run("openPtz({id:'one',name:'Door'})");
  assert.match(p.get('#ptz-error').textContent, /unavailable/);
  assert.doesNotMatch(p.get('#ptz-error').textContent, /secret|name:|rtsp:/);
  assert.ok(p.commands.every(button => button.disabled));
});

test('PTZ shows model tracking and bounded-search status without echoing supplied labels', () => {
  const p = page();
  for (const [mode, text] of [['follow_face', /Following an unrecognized face/],
    ['follow_body', /Face hidden/], ['searching', /briefly searching/],
    ['manual', /paused for manual control/]]) {
    p.ctx.status = {enabled:true,connected:true,tracking:{mode, name:'private-name'}};
    p.run('showPtzStatus(status)');
    assert.match(p.get('#ptz-status').textContent, text);
    assert.doesNotMatch(p.get('#ptz-status').textContent, /private-name/);
  }
  p.ctx.status.tracking.mode = 'unexpected secret text';
  p.run('showPtzStatus(status)');
  assert.equal(p.get('#ptz-status').textContent, 'Camera connected.');
});

test('Camera tracking tab saves on/off immediately without changing movement settings', async () => {
  const p = page();
  p.run("toast=()=>{}; app.trackingCameraID='cam/1'; app.state.cameras=[{id:'cam/1',status:'running'}];");
  p.ctx.nextResult = {config:{enabled:true,auto_tracking:true,pan_step_degrees:12},status:{auto_tracking:true}};
  await p.run('loadTrackingSettings()');
  assert.equal(p.get('#tracking-auto').checked, true);
  assert.equal(p.get('#tracking-pan').value, '12');
  p.get('#tracking-auto').checked = false;
  p.ctx.nextResult = {config:{enabled:true,auto_tracking:false},status:{auto_tracking:false}};
  await p.run('toggleTracking()');
  assert.deepEqual(JSON.parse(p.calls[1].options.body), {auto_tracking:false});
  assert.equal(p.get('#tracking-mode-label').textContent, 'OFF');
  p.get('#tracking-auto').checked = true;
  p.ctx.nextResult = {config:{enabled:true,auto_tracking:true},status:{auto_tracking:true}};
  await p.run('toggleTracking()');
  assert.deepEqual(JSON.parse(p.calls[2].options.body), {enabled:true,auto_tracking:true});
  assert.equal(p.get('#tracking-mode-label').textContent, 'ON');
});

test('movement controls use degrees and convert deadzone percent without overwriting auto switch', async () => {
  const p = page();
  p.run("toast=()=>{}; app.trackingCameraID='one';");
  p.ctx.nextResult = {config:{enabled:true,auto_tracking:false},status:{}};
  await p.run('loadTrackingSettings()');
  p.get('#tracking-pan').value = '15';
  p.get('#tracking-deadzone').value = '30';
  await p.run('saveTrackingMovement({preventDefault(){}})');
  assert.deepEqual(JSON.parse(p.calls[1].options.body), {pan_step_degrees:15,tilt_step_degrees:5,
    deadzone_fraction:.3,cooldown_seconds:.5,settle_seconds:.4,idle_home_seconds:8,
    max_follow_seconds:5,home_dwell_seconds:5});
});

test('tracking displays worker return and home pause even when frame telemetry is stale', () => {
  const p = page();
  p.ctx.status = {auto_tracking:true, moving:true, scan_phase:'returning_home', tracking:{mode:'follow_body'}};
  p.run('showTrackingStatus(status); showPtzStatus(status)');
  assert.match(p.get('#tracking-live-status').textContent, /Scan complete.*Returning/);
  assert.match(p.get('#ptz-status').textContent, /Scan complete.*Returning/);
  p.ctx.status = {...p.ctx.status, moving:false, scan_phase:'home_dwell', home_dwell_remaining_seconds:3.2};
  p.run('showTrackingStatus(status)');
  assert.match(p.get('#tracking-live-status').textContent, /chokepoint for 4 more seconds/);
  p.ctx.status = {...p.ctx.status, scan_phase:'returning_home', error:'private error'};
  p.run('showTrackingStatus(status)');
  assert.match(p.get('#tracking-live-status').textContent, /following is paused.*retries/);
  assert.doesNotMatch(p.get('#tracking-live-status').textContent, /private/);
});

test('failed tracking toggle restores confirmed state and hides backend credentials', async () => {
  const p = page();
  p.run("app.trackingCameraID='one';");
  p.ctx.nextResult = {config:{enabled:true,auto_tracking:true},status:{}};
  await p.run('loadTrackingSettings()');
  p.get('#tracking-auto').checked = false;
  p.run("api=async()=>{throw new Error('rtsp://user:secret@camera')}");
  await p.run('toggleTracking()');
  assert.equal(p.get('#tracking-auto').checked, true);
  assert.match(p.get('#tracking-error').textContent, /Could not save/);
  assert.doesNotMatch(p.get('#tracking-error').textContent, /secret|rtsp/);
});

test('an old camera load cannot overwrite tracking settings for the selected camera', async () => {
  const p = page();
  p.run("app.trackingCameraID='old'; api=()=>new Promise(resolve=>globalThis.finishOld=resolve);");
  const old = p.run('loadTrackingSettings()');
  p.run("app.trackingCameraID='new'; api=async()=>({config:{pan_step_degrees:7,auto_tracking:false},status:{}});");
  await p.run('loadTrackingSettings()');
  p.ctx.finishOld({config:{pan_step_degrees:40,auto_tracking:true},status:{}});
  await old;
  assert.equal(p.get('#tracking-pan').value, '7');
  assert.equal(p.get('#tracking-auto').checked, false);
});
