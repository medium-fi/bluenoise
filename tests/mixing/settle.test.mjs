import test from 'node:test';
import assert from 'node:assert/strict';
import { EscortedBAOAB } from '../../src/mixing/escorted-baoab.js';

function probe() {
  const solver = Object.assign(Object.create(EscortedBAOAB.prototype), {
    engine: { density: new Float32Array(4).fill(0.5), totalMass: 2, width: 2, height: 2 },
    coverage: 1,
    step: 19,
    liveTransport: true,
    ready: true,
    forceValid: true,
  });
  const friction = (frozen = true, changed = false, mixing = {}) => {
    const settings = { frozen, mixing: { temperature: 0.003, friction: 0, ...mixing } };
    const held = solver.heldSampling(settings, changed);
    return solver.thermalSettings(settings, changed, held).mixing.friction;
  };
  return { solver, friction };
}

test('Settle returns to Balanced after 800 steps independent of the particle state', () => {
  const { solver, friction } = probe();
  for (let i = 0; i < 800; i += 2) {
    assert.equal(friction(), 0.03);
    solver.step += 2;
  }
  assert.equal(friction(), 0.12);
  solver.step += 3000;
  assert.equal(friction(), 0.12);
  assert.equal(friction(true, false, { temperature: 0.004 }), 0.03);
});

test('live motion and force refresh bypass the transient, explicit choices win', () => {
  const { solver, friction } = probe();
  assert.equal(friction(false), 0.12);
  assert.equal(friction(true, true), 0.12);
  solver.driven = true;
  assert.equal(friction(), 0.12);
  solver.driven = false;
  assert.equal(friction(), 0.03);
  assert.equal(friction(true, false, { friction: 0.3 }), 0.3);
  assert.equal(friction(true, false, { stepFactor: 0.35 }), 0.12);
  solver.substeps = 3;
  assert.equal(friction(), 0.12);
});
