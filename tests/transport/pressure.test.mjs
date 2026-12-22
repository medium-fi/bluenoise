import { test } from 'node:test';
import assert from 'node:assert/strict';
import { grids, response, grainLevel } from '../../src/transport/pressure.js';
import { register } from '../../src/transport/registration.js';
import { workingSize, transportPasses } from '../../src/transport/image-transport.js';

test('pressure uses packed levels through the last partial parent', () => {
  for (const [w, h] of [
    [768, 576],
    [1024, 768],
    [384, 288],
    [776, 584],
    [40, 16],
  ]) {
    let width = w / 4,
      height = h / 4,
      offset = 0,
      stride = 4;
    const levels = grids(w, h);
    for (const l of levels) {
      assert.deepEqual(l, { w: width, h: height, offset, stride });
      offset += width * height;
      width = Math.ceil(width / 2);
      height = Math.ceil(height / 2);
      stride *= 2;
    }
    const last = levels.at(-1);
    assert.ok(last.stride >= 128 || Math.min(last.w, last.h) <= 5);
  }
});

test('both axes contain complete occupancy cells for unusual image sizes', () => {
  for (const [w, h] of [
    [321, 245],
    [767, 575],
    [901, 663],
    [573, 781],
  ]) {
    const [x, y] = workingSize(w, h, 40000);
    assert.equal(x % 8, 0);
    assert.equal(y % 8, 0);
    assert.ok(Math.abs(y - (x * h) / w) <= 4);
  }
});

const width = 160,
  height = 120;
function shape(dx, dy, background = 1) {
  return Float32Array.from({ length: width * height }, (_, i) => {
    const x = (i % width) - dx,
      y = Math.floor(i / width) - dy;
    return x > 30 && x < 104 && y > 24 && y < 88 ? 0.1 + 0.002 * x + 0.001 * y : background;
  });
}
test('a global change of coordinates uses the forward shift in image pixels', () => {
  for (const [x, y] of [
    [-3, 2],
    [6, -4],
    [0, 1],
    [12, 0],
  ]) {
    assert.deepEqual(register(shape(0, 0), shape(x, y), width, height), [x, y, 0, true]);
  }
});

test('a change at one boundary cannot translate a gray page', () => {
  const stripe = (dx) =>
    Float32Array.from({ length: width * height }, (_, i) =>
      Math.abs((i % width) - 75 - dx) < 28 ? 0.22 : 0.72
    );
  assert.deepEqual(register(stripe(0), stripe(1), width, height).slice(0, 2), [0, 0]);
});

test('flat exposure jumps and sparse sensor changes cannot invent a pan', () => {
  const a = new Float32Array(width * height).fill(0.4);
  for (const b of [a, a.map((v) => v + 0.05), a.map((v, i) => (i % 17 ? v : v - 0.03))]) {
    assert.deepEqual(register(a, b, width, height).slice(0, 2), [0, 0]);
  }
});

test('a moving band is distinguishable from continuing grain across the image', () => {
  const w = 384,
    h = 288;
  let state = 42;
  function noisyBand(dx, block) {
    const grain = Float32Array.from({ length: w * h }, () => {
      state ^= state << 13;
      state ^= state >>> 17;
      state ^= state << 5;
      return 0.04 * (state / 4294967296);
    });
    return grain.map((_, i) => {
      const x = i % w,
        y = Math.floor(i / w);
      const gray = Math.abs(x - 163 - dx) < 55 ? 0.26 : 0.73;
      return gray + grain[w * Math.floor(y / block) + Math.floor(x / block)];
    });
  }
  for (const block of [1, 3]) {
    const a = noisyBand(0, block);
    const quiet = register(a, noisyBand(0, block), w, h);
    const pan = register(a, noisyBand(2, block), w, h);
    assert.deepEqual(quiet.slice(0, 2), [0, 0]);
    assert.deepEqual(pan.slice(0, 2), [0, 0]);
    assert.ok(quiet[2] > 0.9, 'settle on grain alone');
    assert.ok(pan[2] < 0.25, 'respond to a moving edge');
  }
});

test('noisy motion carries velocity through a pan and sheds it at rest', () => {
  assert.deepEqual(response(0), { smoothing: 0, feedback: 0.36, persistence: 0.2 });
  assert.ok(response(0.1).persistence > 0.45);
  assert.ok(response(1).persistence < 0.05 && response(1).feedback < 0.04);
  let previous = response(0);
  for (let i = 1; i <= 1000; i++) {
    const next = response(i / 1000);
    for (const k of Object.keys(next)) {
      assert.ok(next[k] >= 0 && next[k] <= 1);
      assert.ok(Math.abs(next[k] - previous[k]) < 0.01);
    }
    previous = next;
  }
});

test('live transport measures the updated cells without a second vote or print', () => {
  const stages = ['raster', 'advect', 'vote', 'prefix', 'populate', 'integrate'];
  const finish = ['correct', 'separate', 'rebalance', 'finish'];
  const names = [...stages, 'predict', ...finish];
  const kernels = Object.fromEntries(names.map((name) => [name, name]));
  assert.deepEqual(transportPasses(kernels, true), [
    ...stages,
    'predict',
    'integrate',
    ...finish,
  ]);
  assert.deepEqual(transportPasses(kernels, false), [...stages, ...finish]);
});

test('pressure and local fitting share a continuous grain response', () => {
  assert.equal(grainLevel(0), 0);
  assert.equal(grainLevel(0.05), 0.5);
  assert.equal(grainLevel(0.1), 1);
  assert.equal(grainLevel(1), 1);
  for (let i = 0; i <= 100; i++) {
    const noise = i / 100;
    assert.equal(response(noise).smoothing, Math.max(noise, 0.62 * grainLevel(noise)));
  }
});
