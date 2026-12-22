import test from 'node:test';
import assert from 'node:assert/strict';
import { AdaptiveBAOAB } from '../../src/mixing/baoab.js';

function recovery(residuals) {
  const calls = [],
    s = new AdaptiveBAOAB(
      { seed: 7, activeCount: 8 },
      { device: { queue: { writeBuffer() {} } } }
    );
  s.work = { extraForceBatches: 0, forceRepairs: 0 };
  s.solve = async (kind, rounds, rate, reuse) => {
    calls.push({ kind, rounds, rate, reuse });
    s.diagnostics = residuals[Math.min(calls.length - 1, residuals.length - 1)];
  };
  s.repairWeights = async (kick) => {
    calls.push({ repair: kick });
    s.diagnostics = { residualRms: 0, residualMax: 0 };
  };
  return { s, calls };
}
test('force recovery checks both residual norms and preserves the final-kick path', async () => {
  const { s, calls } = recovery([
    { residualRms: 0.0001, residualMax: 0.1 },
    { residualRms: 0.009, residualMax: 0.01 },
    { residualRms: 0.0001, residualMax: 0.01 },
  ]);
  await s.force('step');
  assert.equal(calls[0].kind, 'step');
  assert.equal(calls.length, 3);
  for (const c of calls.slice(1)) {
    assert.equal(c.kind, 'repair');
    assert.equal(c.reuse, true);
    assert.equal(c.rate, 1);
  }
  assert.equal(
    calls.slice(1).reduce((sum, c) => sum + c.rounds, 0),
    20
  );
  assert.equal(s.work.forceRepairs, 0);
});
test('stubborn refreshes retain the full recovery allowance before fallback', async () => {
  const { s, calls } = recovery([{ residualRms: 0.02, residualMax: 0.2 }]);
  await s.force('refresh');
  assert.equal(
    calls.slice(1, -1).reduce((sum, c) => sum + c.rounds, 0),
    44
  );
  assert.ok(calls.slice(0, -1).every((c) => c.kind === 'refresh'));
  assert.deepEqual(calls.at(-1), { repair: false });
  assert.equal(s.work.forceRepairs, 1);
});
test('already converged forces do not enter recovery', async () => {
  const { s, calls } = recovery([{ residualRms: 0.0001, residualMax: 0.01 }]);
  await s.force('step');
  assert.equal(calls.length, 1);
  assert.equal(s.work.extraForceBatches, 0);
});
