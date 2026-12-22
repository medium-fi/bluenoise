import test from 'node:test';
import assert from 'node:assert/strict';
import { ContinuousEngine } from '../../src/geometry/quality.js';
import { SpacetimeStippler } from '../../src/mixing/spacetime-transport.js';
import { GeometryOverflowError } from '../../src/geometry/gpu-transport.js';

function fixture() {
  const e = new ContinuousEngine(8, 8, 32, 42),
    scopes = [];
  const raw = () => {
    const r = new Float32Array(e.activeCount * 4);
    for (let i = 0; i < e.activeCount; i++) {
      r[i * 4] = e.totalMass / e.activeCount;
      r[i * 4 + 3] = 1;
    }
    return r;
  };
  const g = {
    setCount() {},
    measure: async () => raw(),
    device: {
      pushErrorScope() {
        scopes.push('push');
      },
      async popErrorScope() {
        scopes.push('pop');
        return null;
      },
    },
  };
  const solver = new SpacetimeStippler(e, g);
  solver.react = async (raw) => ({ raw, count: 0, rejected: false });
  return { e, g, solver, scopes, raw };
}
test('overflowing refinement and backtracks restore the measured baseline', async () => {
  const { e, solver, scopes } = fixture();
  let before;
  solver.refine = async () => {
    before = e.points.slice();
    e.points[0] += 1;
    throw new GeometryOverflowError('Spacetime', 1, 3);
  };
  solver.measure = async () => {
    throw new GeometryOverflowError('Analytic', 1, 3);
  };
  const dots = await solver.process(new Float32Array(64).fill(0.5));
  assert.deepEqual(e.points, before);
  assert.ok(dots.every(Number.isFinite));
  assert.equal(e.metrics.geometryRejections, 3);
  assert.equal(e.metrics.backtracks, 2);
  assert.equal(e.metrics.stepAccepted, false);
  assert.equal(e.metrics.meritAfter, e.metrics.meritBefore);
  assert.equal(solver.cacheValid, false);
  assert.deepEqual(scopes, ['push', 'pop']);
});
test('an overflowing trial can accept a certified lower-merit backtrack', async () => {
  const { e, solver, raw } = fixture();
  let x;
  solver.refine = async () => {
    x = e.points[0];
    e.points[0] += 0.1;
    throw new GeometryOverflowError('Spacetime', 1, 3);
  };
  solver.measure = async () => {
    const r = raw();
    for (let i = 3; i < r.length; i += 4) r[i] = 0.5;
    return r;
  };
  await solver.process(new Float32Array(64).fill(0.5));
  assert.ok(Math.abs(e.points[0] - (x + 0.05)) < 1e-6);
  assert.equal(e.metrics.stepAccepted, true);
  assert.ok(e.metrics.meritAfter < e.metrics.meritBefore);
  assert.equal(e.metrics.geometryRejections, 1);
  assert.equal(e.metrics.backtracks, 1);
});
test('nonfinite trial coordinates are discarded, and unrelated errors still propagate', async () => {
  const { e, solver, scopes } = fixture();
  let before;
  solver.refine = async () => {
    before = e.points.slice();
    e.points[0] = NaN;
    throw new GeometryOverflowError('Spacetime', 1, 3);
  };
  solver.measure = async () => {
    throw Error('Must not measure a nonfinite backtracking ray');
  };
  await solver.process(new Float32Array(64).fill(0.5));
  assert.deepEqual(e.points, before);
  assert.equal(e.metrics.stepAccepted, false);
  solver.refine = async () => {
    throw Error('Device lost');
  };
  await assert.rejects(solver.process(new Float32Array(64).fill(0.5)), /Device lost/);
  assert.deepEqual(scopes, ['push', 'pop', 'push', 'pop']);
});
test('overflowing reaction restores identities and recomputes the original cells', async () => {
  const { e, g } = fixture();
  e.prepare(new Float32Array(64).fill(0.5), { mode: 'lloyd' });
  const solver = new SpacetimeStippler(e, g),
    n = e.activeCount;
  Object.assign(solver, {
    target: e.totalMass / n,
    kappa: 16,
    proximal: 0.08,
    birthPrice: 0,
    anchors: e.points.slice(0, 2 * n),
  });
  const raw = new Float32Array(4 * n);
  for (let i = 1; i < n; i++) raw[i * 4] = solver.target * 2;
  const before = {
    points: e.points.slice(),
    powers: e.powers.slice(),
    ids: e.ids.slice(),
    anchors: solver.anchors.slice(),
  };
  solver.candidate = () => [2.1, 2.3, 1];
  let calls = 0;
  solver.measure = async () => {
    if (++calls === 1) throw new GeometryOverflowError('Analytic', 1, 3);
    return raw;
  };
  const result = await solver.react(raw);
  assert.equal(result.rejected, true);
  assert.equal(result.count, 0);
  assert.equal(result.raw, raw);
  for (const name of ['points', 'powers', 'ids']) assert.deepEqual(e[name], before[name]);
  assert.deepEqual(solver.anchors, before.anchors);
  assert.equal(calls, 2);
  assert.equal(solver.geometryRejections, 1);
});
