const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../src/chokepoint/web/facility.js"), "utf8");
const context = vm.createContext({window: {}, document: {addEventListener() {}}});
vm.runInContext(source, context);
const geometry = context.window.facilityUI.geometry;
const point = (...args) => Array.from(geometry.pointFromRect(...args));

test("drawing maps the displayed frame to normalized coordinates regardless of resolution", () => {
  assert.deepEqual(point(330, 220, {left: 10, top: 40, width: 640, height: 360}), [.5, .5]);
  assert.deepEqual(point(202, 158, {left: 10, top: 50, width: 384, height: 216}), [.5, .5]);
  assert.deepEqual(point(-10, 900, {left: 10, top: 50, width: 384, height: 216}), [0, 1]);
  assert.throws(() => point(1, 1, {left: 0, top: 0, width: 0, height: 100}), /drawable area/);
});

test("zone validation accepts convex and concave boundaries with either winding", () => {
  const rectangle = [[.1, .1], [.8, .1], [.8, .9], [.1, .9]];
  const concave = [[.1, .1], [.8, .1], [.4, .4], [.8, .9], [.1, .9]];
  for (const points of [rectangle, rectangle.toReversed(), concave]) {
    assert.equal(geometry.polygonError(points), "");
  }
});

test("zone validation refuses degenerate, out-of-frame, repeated, and crossed boundaries", () => {
  const invalid = [[], [[0, 0], [1, 1]], [[0, 0], [.5, .5], [1, 1]],
    [[0, 0], [1, 0], [1, 1], [0, 0]], [[0, 0], [1, 0], [1.1, 1]],
    [[0, 0], [1, 0], [NaN, 1]], [[0, 0], [1, 0], [Infinity, 1]],
    [[.1, .1], [.9, .8], [.1, .8], [.9, .1]],
    [[.1, .1], [.8, .1], [.3, .1], [.8, .8], [.1, .8]],
    Array.from({length: 33}, (_, i) => [i / 33, i / 33])];
  for (const points of invalid) assert.notEqual(geometry.polygonError(points), "");
});
