import test from 'node:test';
import assert from 'node:assert/strict';
import { StippleEngine } from '../../src/geometry/engine.js';
import {
  populationTarget,
  transferMomenta,
  baoabParameters,
} from '../../src/mixing/baoab-state.js';
import { softReference } from '../reference/baoab-reference.js';
import { softNewtonDirection } from '../reference/soft-laplacian-reference.js';

test('population follows main-app ink convention without changing mark radius', () => {
  const e = new StippleEngine(32, 24, 128, 7),
    gray = new Float32Array(32 * 24),
    radius = e.fixedRadius;
  for (const density of [0.1, 0.9, 0.3, 0, 1]) {
    gray.fill(1 - density);
    for (let i = 0; i < 20; i++) e.prepare(gray, { resetOnCut: false });
    assert.ok(Math.abs(e.activeCount - populationTarget(e.totalMass, 32 * 24, 128)) < 3);
    assert.equal(e.fixedRadius, radius);
  }
});

test('slot compaction retains survivor momentum, births alone draw new velocities', () => {
  const e = new StippleEngine(32, 24, 8, 7);
  e.prepare(new Float32Array(32 * 24).fill(0.5));
  const ids = e.ids.slice(0, e.activeCount),
    state = Float32Array.from({ length: ids.length * 4 }, (_, i) => i + 0.25);
  e.removeSite(1);
  e.resetSite(e.activeCount++, 3, 4, 1);
  let calls = 0;
  const out = transferMomenta(ids, state, e.ids.subarray(0, e.activeCount), 0.004, () => {
    calls++;
    return 1;
  });
  assert.equal(out.births, 1);
  assert.equal(out.deaths, 1);
  assert.equal(calls, 2);
  for (let i = 0; i < e.activeCount; i++) {
    const old = ids.indexOf(e.ids[i]);
    if (old < 0) continue;
    assert.equal(out.state[4 * i], state[4 * old]);
    assert.equal(out.state[4 * i + 1], state[4 * old + 1]);
    assert.equal(out.state[4 * i + 2], 0);
    assert.equal(out.state[4 * i + 3], 0);
  }
});

test('large image changes do not reset surviving identities in mixing preparation', () => {
  const e = new StippleEngine(32, 24, 128, 7),
    a = new Float32Array(32 * 24),
    b = new Float32Array(32 * 24);
  for (let i = 0; i < a.length; i++) {
    a[i] = i % 32 < 16 ? 0.1 : 0.9;
    b[i] = 1 - a[i];
  }
  e.prepare(a, { resetOnCut: false });
  const ids = e.ids.slice(0, e.activeCount);
  e.prepare(b, { resetOnCut: false });
  assert.deepEqual(e.ids.slice(0, e.activeCount), ids);
});

test('OU uses the declared temperature, including the exact zero-noise limit', () => {
  for (const n of [1, 1024, 100000]) {
    const p = baoabParameters(768, 576, n, 10000, { temperature: 0.003, friction: 0.01 });
    assert.ok(Math.abs(p.decay * p.decay * 0.003 + p.noise * p.noise - 0.003) < 1e-16);
    assert.equal(p.target, 10000 / n);
  }
  assert.equal(baoabParameters(32, 24, 1, 1, { temperature: 0 }).noise, 0);
  assert.throws(() => baoabParameters(32, 24, 0, 0));
  assert.throws(() => baoabParameters(32, 24, 4, 2, { temperature: 0.1 }));
});

test('independent soft-BNOT envelope gradient matches finite differences', () => {
  const w = 6,
    h = 4,
    density = Float64Array.from({ length: w * h }, (_, i) => 0.1 + (0.8 * (i % 7)) / 6);
  const points = Float64Array.from([0.8, 0.8, 2.4, 0.9, 4.7, 0.5, 0.7, 3.2, 3.1, 2.8, 5.3, 3.1]);
  const r = softReference(points, density, w, h);
  assert.ok(r.converged);
  for (let k = 0; k < points.length; k++) {
    const a = points.slice(),
      b = points.slice(),
      epsilon = 1e-5,
      size = k % 2 ? h : w;
    a[k] += epsilon * size;
    b[k] -= epsilon * size;
    const fd =
      (softReference(a, density, w, h).energy - softReference(b, density, w, h).energy) /
      (2 * epsilon);
    assert.ok(Math.abs(fd - r.gradient[k]) < 2e-6);
  }
});

test('exceptional ridge solve preserves the constant mode', () => {
  const edges = [
      [0, 1, 1e5],
      [1, 2, 0.1],
      [2, 3, 1e5],
    ],
    rhs = Float64Array.from([2, 2, 0, 0]),
    ridge = 0.125;
  const x = softNewtonDirection(edges, rhs, ridge, { tolerance: 1e-10 }),
    ax = x.map((v) => ridge * v);
  for (const [i, j, c] of edges) {
    const v = c * (x[i] - x[j]);
    ax[i] += v;
    ax[j] -= v;
  }
  assert.ok(Math.abs(x.reduce((a, b) => a + b, 0) - 32) < 1e-7);
  for (let i = 0; i < 4; i++) assert.ok(Math.abs(ax[i] - rhs[i]) < 1e-7);
});

test('source jump preserves old endpoint gradients through compaction and gives births zero old force', () => {
  const ids = Uint32Array.of(10, 11, 12),
    state = Float32Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
  const result = transferMomenta(ids, state, Uint32Array.of(12, 13, 10), 0.004, () => 1, {
    retainForces: true,
  });
  assert.deepEqual(result.state.slice(0, 4), state.slice(8, 12));
  assert.deepEqual(result.state.slice(8, 12), state.slice(0, 4));
  assert.deepEqual(result.state.slice(6, 8), Float32Array.of(0, 0));
  assert.equal(result.births, 1);
  assert.equal(result.deaths, 1);
});
