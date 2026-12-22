import test from 'node:test';
import assert from 'node:assert/strict';
import { StippleEngine } from '../../src/geometry/engine.js';
test('deferred population preserves identities until current-frame cell mass is measured', () => {
  const e = new StippleEngine(32, 24, 300, 42),
    gray = new Float32Array(32 * 24).fill(0.5);
  e.prepare(gray);
  const n = e.activeCount,
    ids = e.ids.slice();
  e.prepare(gray, { ink: 0.8, managePopulation: false });
  assert.equal(e.activeCount, n);
  assert.deepEqual(e.ids, ids);
  assert.ok(e.densityChange > 0);
  e.prepare(gray, { ink: 0.8, managePopulation: false });
  assert.equal(e.densityChange, 0);
  e.prepare(gray, { ink: 0.9, managePopulation: false });
  assert.ok(e.densityChange > 0, 'An ink-only change must invalidate cached cell integrals');
  e.prepare(gray.fill(1), { managePopulation: false });
  assert.equal(e.activeCount, 0);
  e.prepare(gray.fill(0.5), { managePopulation: false });
  assert.equal(e.activeCount, n, 'Deferred management must still initialize after a white frame');
});
