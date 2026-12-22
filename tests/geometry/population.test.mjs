import test from 'node:test';
import assert from 'node:assert/strict';
import { StippleEngine } from '../../src/geometry/engine.js';

test('birth weights match the local power envelope under any common gauge', () => {
  const e = new StippleEngine(64, 48, 200, 42);
  e.process(new Float32Array(64 * 48).fill(0.6));
  const x = 31.2,
    y = 20.7,
    original = e.insertionPower(x, y);
  let oldCost = Infinity;
  for (let i = 0; i < e.activeCount; i++)
    oldCost = Math.min(
      oldCost,
      (x - e.points[i * 2]) ** 2 + (y - e.points[i * 2 + 1]) ** 2 - e.powers[i]
    );
  assert.ok(Math.abs(-original - oldCost) < 1e-10);
  for (let i = 0; i < e.activeCount; i++) e.powers[i] -= 500;
  assert.ok(Math.abs(e.insertionPower(x, y) - (original - 500)) < 1e-10);
});

test('population growth preserves power assignments under a shifted gauge', () => {
  const a = new StippleEngine(64, 48, 200, 42),
    b = new StippleEngine(64, 48, 200, 42);
  const gray = new Float32Array(64 * 48).fill(0.6);
  for (let frame = 0; frame < 8; frame++) {
    a.process(gray);
    b.process(gray);
  }
  for (let i = 0; i < b.activeCount; i++) b.powers[i] -= 500;
  a.prepare(gray.fill(0.5));
  b.prepare(gray);
  assert.equal(a.activeCount, b.activeCount);
  assert.deepEqual(a.points, b.points);
  for (let i = 0; i < a.activeCount; i++)
    assert.ok(Math.abs(a.powers[i] - b.powers[i] - 500) < 1e-9);
  a.accumulate();
  b.accumulate();
  assert.deepEqual(a.bm, b.bm);
});

test('unsupported-site relocation preserves the local gauge', () => {
  const a = new StippleEngine(64, 48, 200, 42),
    b = new StippleEngine(64, 48, 200, 42);
  const gray = new Float32Array(64 * 48).fill(0.6);
  a.process(gray);
  b.process(gray);
  for (let i = 0; i < b.activeCount; i++) b.powers[i] -= 500;
  for (const e of [a, b]) {
    const x = Math.floor(e.points[0]),
      y = Math.floor(e.points[1]);
    e.density[y * 64 + x] = 0;
    e.mass[0] = 0;
    e.empty[0] = 5;
    e.finish();
  }
  assert.equal(a.ids[0], b.ids[0]);
  assert.deepEqual(a.points, b.points);
  for (let i = 0; i < a.activeCount; i++)
    assert.ok(Math.abs(a.powers[i] - b.powers[i] - 500) < 1e-9);
});
