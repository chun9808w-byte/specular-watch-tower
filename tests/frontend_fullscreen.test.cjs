const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../src/chokepoint/web/app.js'), 'utf8')
  .replace(/\ninitialize\(\);\s*$/, '\n');

function page() {
  const listeners = new Map(), roots = new Map(), revoked = [];
  let document;
  function element() {
    const attributes = new Map(), classes = new Set(), children = new Map();
    const node = {dataset: {}, isConnected: true, hidden: false, textContent: '', innerHTML: '', open: false,
      classList: {add: x => classes.add(x), remove: x => classes.delete(x), contains: x => classes.has(x),
        toggle(x, on) { if (on) classes.add(x); else classes.delete(x); }},
      setAttribute: (key, value) => attributes.set(key, value), getAttribute: key => attributes.get(key) ?? null,
      removeAttribute: key => attributes.delete(key), addEventListener() {},
      querySelector(selector) {
        if (selector === '.empty-state') return null;
        if (!children.has(selector)) { const child = element(); child.parent = node; children.set(selector, child); }
        return children.get(selector);
      },
      querySelectorAll() { return []; },
      closest(selector) { return selector === '.camera-card' || selector === '[data-camera]' ? this.parent ?? this : null; },
      contains(target) { return target === node || [...children.values()].some(child => child.contains(target)); },
      focus() { document.activeElement = node; },
      append(child) { child.parent = node; },
      remove() { node.isConnected = false; },
    };
    return node;
  }
  document = {hidden: false, fullscreenElement: null, fullscreenEnabled: true,
    body: element(), activeElement: null,
    querySelector(selector) { if (!roots.has(selector)) roots.set(selector, element()); return roots.get(selector); },
    querySelectorAll() { return []; }, createElement: element,
    addEventListener(name, callback) { if (!listeners.has(name)) listeners.set(name, []); listeners.get(name).push(callback); },
    async exitFullscreen() { document.fullscreenElement = null; emit('fullscreenchange'); },
  };
  const emit = (name, event = {}) => { for (const callback of listeners.get(name) || []) callback(event); };
  const context = vm.createContext({document, window: {addEventListener() {}}, location: {hash: ''},
    history: {replaceState() {}}, console, FormData: class {}, setTimeout() {}, clearTimeout() {},
    URL: {revokeObjectURL(url) { revoked.push(url); }},
    fetch() { throw Error('Fullscreen must not start a second stream or make API requests'); }});
  vm.runInContext(source, context);
  const run = code => vm.runInContext(code, context);
  run('app.connected = true; app.view = "overview";');
  function card(grid = 'overview-camera-grid') {
    const result = element();
    result.dataset = {camera: 'same-camera', grid, previewActive: 'true', epoch: '1'};
    result._previewGeneration = 7;
    result._previewURL = 'blob:existing-frame';
    result.querySelector('img').setAttribute('src', result._previewURL);
    result.querySelector('.camera-title').textContent = 'Lab entrance';
    result.querySelector('.camera-overlay').setAttribute('viewBox', '0 0 640 480');
    result.querySelector('.camera-overlay').setAttribute('preserveAspectRatio', 'xMidYMid meet');
    result.button = result.querySelector('[data-action=fullscreen-camera]');
    return result;
  }
  const select = target => { context.card = target; context.button = target.button; };
  return {context, document, emit, run, card, select, revoked};
}

test('native fullscreen uses the existing image and overlay, and browser Escape restores the card', async () => {
  const p = page(), card = p.card(); p.select(card);
  card.requestFullscreen = async () => { p.document.fullscreenElement = card; p.emit('fullscreenchange'); };
  await p.run('performAction("fullscreen-camera", button)');
  assert.equal(p.document.fullscreenElement, card);
  assert.equal(card.classList.contains('camera-expanded'), true);
  assert.equal(card.button.getAttribute('aria-pressed'), 'true');
  assert.equal(p.document.activeElement, card.button);
  assert.equal(p.run('previewRequestIsCurrent(card, {generation: 7, epoch: "1"})'), true);
  assert.equal(card.querySelector('img').getAttribute('src'), 'blob:existing-frame');
  assert.equal(card.querySelector('.camera-overlay').getAttribute('viewBox'), '0 0 640 480');
  assert.equal(card.querySelector('.camera-overlay').getAttribute('preserveAspectRatio'), 'xMidYMid meet');
  assert.deepEqual(p.revoked, []);
  p.document.fullscreenElement = null;
  p.emit('fullscreenchange');
  assert.equal(p.run('cameraFullscreen'), null);
  assert.equal(card.classList.contains('camera-expanded'), false);
  assert.equal(card.button.getAttribute('aria-pressed'), 'false');
  assert.equal(card.getAttribute('role'), null);
  assert.equal(p.document.activeElement, card.button);
});

test('unsupported fullscreen expands the card, traps focus, and closes with Escape without stopping its stream', async () => {
  const p = page(), card = p.card(); p.select(card);
  await p.run('toggleCameraFullscreen(button)');
  assert.equal(p.document.body.classList.contains('camera-fullscreen-open'), true);
  assert.equal(card.getAttribute('role'), 'dialog');
  assert.equal(card.getAttribute('aria-modal'), 'true');
  let prevented = 0;
  p.document.activeElement = p.document.body;
  p.emit('keydown', {key: 'Tab', shiftKey: true, preventDefault() { prevented++; }});
  assert.equal(p.document.activeElement, card.button);
  p.document.activeElement = p.document.body;
  p.emit('focusin', {target: p.document.body});
  assert.equal(p.document.activeElement, card.button);
  p.emit('keydown', {key: 'Escape', preventDefault() { prevented++; }});
  assert.equal(prevented, 2);
  assert.equal(p.run('cameraFullscreen'), null);
  assert.equal(p.document.body.classList.contains('camera-fullscreen-open'), false);
  assert.equal(card.querySelector('img').getAttribute('src'), 'blob:existing-frame');
  assert.equal(card._previewGeneration, 7);
});

test('rejected browser fullscreen retains a usable enlarged view without exposing browser error details', async () => {
  const p = page(), card = p.card(); p.select(card);
  card.requestFullscreen = async () => { throw Error('browser-private-error'); };
  await p.run('toggleCameraFullscreen(button)');
  assert.equal(card.classList.contains('camera-expanded'), true);
  assert.equal(card.querySelector('.camera-fullscreen-help').textContent, 'Expanded view · Esc to close');
  await p.run('toggleCameraFullscreen(button)');
  assert.equal(card.classList.contains('camera-expanded'), false);
  assert.equal(p.run('cameraFullscreen'), null);
});

test('fullscreen is scoped to the selected card even when both grids show the same camera', async () => {
  const p = page(), overview = p.card(), cameras = p.card('camera-grid');
  p.select(overview);
  await p.run('toggleCameraFullscreen(button)');
  p.select(cameras);
  await p.run('toggleCameraFullscreen(button)');
  assert.equal(overview.classList.contains('camera-expanded'), false);
  assert.equal(cameras.classList.contains('camera-expanded'), true);
  assert.equal(overview.querySelector('img').getAttribute('src'), 'blob:existing-frame');
  assert.equal(cameras.querySelector('img').getAttribute('src'), 'blob:existing-frame');
});

test('changing dashboard tabs exits fullscreen without stealing focus back to a hidden camera', async () => {
  const p = page(), card = p.card(); p.select(card);
  await p.run('toggleCameraFullscreen(button)');
  p.document.activeElement = p.document.body;
  p.run('stopWebcam = () => {}; refreshRecords = () => {}; renderCameraGrids = () => {}; navigate("performance");');
  assert.equal(p.run('cameraFullscreen'), null);
  assert.equal(p.document.body.classList.contains('camera-fullscreen-open'), false);
  assert.equal(p.document.activeElement, p.document.body);
});

test('removing the expanded camera releases fullscreen and lets normal preview cleanup run', async () => {
  const p = page(), card = p.card(); p.select(card);
  p.run('gridMaps.set("overview-camera-grid", new Map([["same-camera", card]]));');
  await p.run('toggleCameraFullscreen(button)');
  p.document.activeElement = p.document.body;
  p.run('app.state.cameras = []; renderCameraGrids();');
  assert.equal(p.run('cameraFullscreen'), null);
  assert.equal(card.isConnected, false);
  assert.equal(p.document.body.classList.contains('camera-fullscreen-open'), false);
  assert.equal(p.document.activeElement, p.document.body);
  assert.deepEqual(p.revoked, ['blob:existing-frame']);
});

test('late browser fullscreen completion cannot resurrect a camera view already closed', async () => {
  const p = page(), card = p.card(); p.select(card);
  let complete;
  card.requestFullscreen = () => new Promise(resolve => { complete = () => { p.document.fullscreenElement = card; resolve(); }; });
  const opening = p.run('toggleCameraFullscreen(button)');
  await p.run('closeCameraFullscreen()');
  complete();
  await opening;
  assert.equal(p.document.fullscreenElement, null);
  assert.equal(p.run('cameraFullscreen'), null);
  assert.equal(p.document.body.classList.contains('camera-fullscreen-open'), false);
});

test('new cards expose separate fullscreen controls in Overview and Cameras', () => {
  const p = page();
  p.run('app.state.cameras = [{id:"one", name:"Door A", status:"stopped"}]; renderCameraGrids();');
  for (const grid of ['overview-camera-grid', 'camera-grid']) {
    p.context.grid = grid;
    const card = p.run('gridMaps.get(grid).get("one")');
    assert.match(card.innerHTML, /data-action="fullscreen-camera"/);
    assert.equal(card.querySelector('[data-action=fullscreen-camera]').getAttribute('aria-label'), 'View fullscreen: Door A');
    assert.equal(card.querySelector('[data-action=fullscreen-camera]').getAttribute('aria-pressed'), 'false');
  }
});
