import test from 'node:test';
import assert from 'node:assert/strict';
import { DotFades } from '../../src/print/dot-fades.js';
import { createDotRenderer } from '../../src/print/dot-renderer.js';

const radius = 0.001;
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-7, `${a} != ${b}`);
// A ring of four sites, a distant fifth, and optionally one changing site.
function ring(f, time, gap, center, pan = 0, shuffle = false) {
  const x = 0.5078 + pan,
    y = 0.51;
  const sites = [
    [1, x + gap, y],
    [2, x - gap, y],
    [3, x, y + gap / 0.75],
    [4, x, y - gap / 0.75],
    [5, x + 0.1, y],
  ];
  if (center) sites.push([6, x, y]);
  if (shuffle) sites.reverse();
  const vertices = new Float32Array(sites.flatMap(([, u, v]) => [u, v, radius]));
  const saved = vertices.slice();
  f.push(vertices, new Uint32Array(sites.map(([id]) => id)), time);
  assert.deepEqual(vertices, saved);
}

test('a birth opens space together and preserves the group pan after ID compaction', () => {
  const f = new DotFades();
  ring(f, 0, 0.003, false);
  ring(f, 32, 0.0032, true, 0.025, true);
  const o = f.offsets;
  assert.ok(o);
  assert.ok(o[10] < 0 && o[8] > 0 && o[7] < 0 && o[5] > 0);
  near(o[10], -o[8]);
  near(o[10], o[7] * 0.75);
  near(o[7], -o[5]);
  assert.deepEqual(o.slice(0, 4), new Float32Array(4));
  near((f.vertices[15] + o[10] + f.vertices[12] + o[8]) / 2, 0.5078 + 0.025);
  near(f.residual(32), 1);
  near(f.residual(48), 0.5);
  near(f.residual(64), 0);
  assert.ok(f.opacity(0, 64) < 1);
  ring(f, 70, 0.0032, true, 0.025);
  assert.equal(f.offsets, null);
});

test('departure delays only the closing motion, with a bounded end time', () => {
  const f = new DotFades();
  ring(f, 0, 0.0032, true);
  ring(f, 70, 0.003, false);
  assert.ok(f.offsets[0] > 0 && f.offsets[2] < 0);
  assert.ok(f.offsets.every((a) => Math.abs(a) <= (radius * 0.5) / 0.75));
  near(f.residual(110), 0);
  assert.ok(f.opacity(5, 90) > 0);
  f.reset();
  assert.equal(f.offsets, null);
  assert.equal(f.residual(90), 0);
});

test('a pan, motion with the wrong sign, or a fast edge adds no local gesture', () => {
  for (const gap of [0.003, 0.0028, 0.004]) {
    const f = new DotFades();
    ring(f, 0, 0.003, false);
    ring(f, 30, gap, true, 0.02);
    assert.equal(f.offsets, null);
  }
});

test('adjacent arrivals cannot push a neighbor beyond half a nominal radius', () => {
  const f = new DotFades();
  ring(f, 0, 0.003, false);
  const v = f.vertices.slice();
  const dots = new Float32Array(21);
  for (let i = 0; i < 5; i++) {
    dots[i * 3] = v[i * 3] + (i === 0 ? 0.00055 : i === 1 ? -0.00055 : 0);
    dots[i * 3 + 1] = v[i * 3 + 1];
    dots[i * 3 + 2] = radius;
  }
  dots.set([0.5078, 0.509, radius, 0.5078, 0.511, radius], 15);
  f.push(dots, new Uint32Array([1, 2, 3, 4, 5, 6, 7]), 32);
  let dx = 0,
    dy = 0;
  assert.ok(f.offsets);
  for (let i = 0; i < f.count; i++) {
    const x = f.offsets[2 * i],
      y = f.offsets[2 * i + 1];
    dx += x;
    dy += y;
    assert.ok(Math.hypot(x, y * 0.75) <= 0.5 * radius + 1e-8);
  }
  near(dx, 0);
  near(dy, 0);
});

test('Canvas previews the local step and returns to the exact solved positions', () => {
  const f = new DotFades();
  ring(f, 0, 0.003, false);
  ring(f, 30, 0.0032, true);
  const marks = [];
  const canvas = {
    getContext: (type) => (type === '2d' ? ctx : null),
    getBoundingClientRect: () => ({ width: 0, height: 0 }),
  };
  const ctx = {
    canvas,
    beginPath() {},
    moveTo() {},
    fillRect() {},
    fill() {},
    arc(x, y, r) {
      marks.push([x, y, r]);
    },
  };
  const draw = createDotRenderer(
    canvas,
    () => radius,
    () => false,
    () => 1000
  );
  draw.fades(f, 45);
  near(marks[0][0] / 1000, f.vertices[0] + f.offsets[0] * 0.5);
  near(marks[0][2], 1);
  marks.length = 0;
  draw.fades(f, 200);
  near(marks[0][0] / 1000, f.vertices[0]);
});
