import test from 'node:test';
import assert from 'node:assert/strict';
import { DotFades } from '../../src/print/dot-fades.js';
import { createDotRenderer } from '../../src/print/dot-renderer.js';

function push(fades, now, ids, x = ids.map(() => 0.4)) {
  const dots = new Float32Array(x.flatMap((u) => [u, 0.5, 0.002]));
  const snapshot = dots.slice();
  fades.push(dots, new Uint32Array(ids), now);
  assert.deepEqual(dots, snapshot);
}
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-5, `${a} != ${b}`);

test('shuffled survivors move immediately and only arrivals and departures fade', () => {
  const f = new DotFades();
  push(f, 0, [5, 9, 7], [0.2, 0.3, 0.4]);
  assert.equal(f.until, 0);
  push(f, 20, [7, 5, 11], [0.41, 0.25, 0.8]);
  assert.equal(f.count, 4);
  near(f.vertices[0], 0.41);
  near(f.vertices[3], 0.25);
  assert.equal(f.opacity(0, 20), 1);
  assert.equal(f.opacity(1, 20), 1);
  assert.ok(f.opacity(2, 20) < 0.001);
  assert.ok(f.opacity(3, 20) > 0.999);
  for (const time of [20, 48, 75, 109, 120]) near(f.opacity(2, time) + f.opacity(3, time), 1);
  const halfway = f.opacity(2, 68);
  assert.ok(halfway > 0.49 && halfway < 0.51);
  push(f, 68, [11, 7, 5]);
  near(f.opacity(0, 68), halfway);
  assert.equal(f.opacity(0, 120), 1);
  assert.equal(f.opacity(3, 120), 0);
  push(f, 121, [5, 7, 11]);
  assert.equal(f.count, 3);
  assert.equal(f.until, 121);
});

test('a one-frame arrival reverses gently, and further frames cannot extend a departure', () => {
  const f = new DotFades();
  push(f, 0, [5]);
  push(f, 32, [5, 9]);
  const peak = f.opacity(1, 64);
  assert.ok(peak > 0 && peak < 0.28);
  push(f, 64, [5]);
  assert.ok(f.opacity(1, 64) <= peak && f.opacity(1, 64) > peak - 0.002);
  const expiry = f.until;
  for (let t = 70; t < 95; t += 5) {
    push(f, t, [5]);
    near(f.until, expiry);
    assert.ok(f.opacity(1, t) < peak);
  }
  push(f, 97, [5]);
  assert.equal(f.count, 1);
});

test('departing ink follows nearby survivors through a pan', () => {
  const f = new DotFades();
  push(f, 0, [4, 7, 3], [0.502, 0.508, 0.9]);
  push(f, 30, [3, 4], [0.89, 0.522]);
  near(f.vertices[6], 0.528);
  push(f, 60, [4, 3], [0.522, 0.88]);
  near(f.vertices[6], 0.528);
});

test('a large exposure change catches up faster than an isolated switch', () => {
  const f = new DotFades();
  const ids = Array.from({ length: 4000 }, (_, i) => i + 1);
  push(f, 0, ids);
  push(f, 30, ids.slice(0, 3700));
  assert.ok(f.until <= 63);
  assert.equal(f.opacity(3700, 63), 0);
  push(f, 63, ids);
  assert.equal(f.count, 4000);
  assert.equal(f.opacity(3700, 96), 1);
});

test('first frames, source cuts, empty fields, long stalls and resets are immediate', () => {
  const f = new DotFades();
  for (const [now, ids] of [
    [0, [1, 2]],
    [10, [3, 4]],
    [20, []],
    [30, [6, 7]],
    [900, [6, 9]],
  ]) {
    push(f, now, ids);
    assert.equal(f.count, ids.length);
    assert.equal(f.until, now);
    if (ids.length) assert.equal(f.opacity(1, now), 1);
  }
  push(f, 930, [6]);
  f.reset();
  assert.equal(f.receivedAt, null);
  push(f, 940, [6, 8]);
  assert.equal(f.opacity(1, 940), 1);
  assert.equal(f.count, 2);
});

test('Canvas fallback changes coverage at a fixed radius and restores opaque drawing', () => {
  const f = new DotFades(),
    marks = [];
  const canvas = {
    getBoundingClientRect: () => ({ width: 0, height: 0 }),
    getContext: (name) => (name === '2d' ? context : null),
  };
  const context = {
    canvas,
    globalAlpha: 1,
    beginPath() {},
    moveTo() {},
    fillRect() {},
    fill() {},
    arc(x, y, r) {
      marks.push([r, this.globalAlpha]);
    },
  };
  const draw = createDotRenderer(
    canvas,
    () => 0.002,
    () => true,
    () => 1000
  );
  push(f, 0, [5]);
  push(f, 20, [5, 9]);
  draw.fades(f, 68);
  assert.deepEqual(marks[0], [2, 1]);
  assert.equal(marks[1][0], 2);
  near(marks[1][1], f.opacity(1, 68));
  assert.equal(context.globalAlpha, 1);
});
