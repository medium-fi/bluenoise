import test from 'node:test';
import assert from 'node:assert/strict';
import { autoToneSteps, assessAutoTone, AUTO_LIMITS } from '../../src/studio/auto-tone.js';
import { ToneMapper, toneValue } from '../../src/studio/tone.js';
import { random } from '../../src/geometry/engine.js';
const finish = (steps) => {
  let result;
  do {
    result = steps.next();
  } while (!result.done);
  return result.value;
};
const ramp = (a, b, n = 4096) =>
  Float32Array.from({ length: n }, (_, i) => a + ((b - a) * i) / (n - 1));

test('Auto leaves empty, solid, nearly flat noise and already broad sources alone', () => {
  for (const raw of [
    new Float32Array(),
    new Float32Array(100).fill(0),
    new Float32Array(100).fill(1),
    new Float32Array(100).fill(0.5),
    ramp(0.49, 0.51),
    ramp(0, 1),
  ])
    assert.equal(finish(autoToneSteps(raw)).changed, false);
});
test('Auto expands useful midtone contrast, preserves endpoints and is deterministic', () => {
  const raw = ramp(0.4, 0.6),
    original = raw.slice(),
    result = finish(autoToneSteps(raw));
  assert.equal(result.changed, true);
  assert.deepEqual(raw, original);
  assert.ok(toneValue(0.6, result.settings) - toneValue(0.4, result.settings) > 0.2);
  assert.equal(toneValue(0, result.settings), 0);
  assert.equal(toneValue(1, result.settings), 1);
  assert.deepEqual(finish(autoToneSteps(raw)), result);
  assert.equal(result.assessment.safe, true);
});
test('Auto preserves negative space and bounds actual ink/light population changes', () => {
  const fixtures = [
    ramp(0.03, 0.4),
    ramp(0.65, 0.95),
    Float32Array.from({ length: 10000 }, (_, i) =>
      i < 8000 ? 1 : 0.1 + (0.6 * (i - 8000)) / 1999
    ),
    Float32Array.from({ length: 10000 }, (_, i) =>
      i < 8000 ? 0 : 0.2 + (0.6 * (i - 8000)) / 1999
    ),
  ];
  const rng = random(27);
  for (let n = 0; n < 15; n++) {
    const offset = rng() * 0.6,
      width = 0.1 + rng() * (1 - offset - 0.1);
    fixtures.push(Float32Array.from({ length: 2000 }, () => offset + rng() * width));
  }
  let changed = 0;
  for (const raw of fixtures)
    for (const light of [false, true])
      for (const ink of [0.5, 1, 1.4]) {
        const result = finish(autoToneSteps(raw, { light, ink }));
        if (!result.changed) continue;
        changed++;
        const check = assessAutoTone(raw, result.settings, { light, ink });
        assert.equal(check.safe, true);
        assert.ok(Math.abs(check.massDelta) <= Math.min(0.02, 0.1 * check.before) + 1e-7);
        assert.ok(check.redistributed <= AUTO_LIMITS.redistributedMass + 1e-7);
        assert.ok(check.newBlack <= 0.002 && check.newWhite <= 0.002);
        const mapper = new ToneMapper();
        mapper.set(result.settings);
        let previous = 0;
        for (let i = 0; i <= 1000; i++) {
          const value = mapper.map(i / 1000);
          assert.ok(value >= previous - 1e-8 && value <= 1);
          previous = value;
        }
      }
  assert.ok(changed > 30);
});
test('Auto copies its capture before yielding; transfer/reuse cannot change its result', () => {
  const raw = ramp(0.35, 0.65),
    expected = finish(autoToneSteps(raw));
  const steps = autoToneSteps(raw);
  assert.equal(steps.next().done, false);
  structuredClone(raw.buffer, { transfer: [raw.buffer] });
  assert.equal(raw.byteLength, 0);
  assert.deepEqual(finish(steps), expected);
});
test('outliers cannot turn Auto into a full-range histogram stretch', () => {
  const raw = ramp(0.4, 0.6, 10000);
  raw[0] = 0;
  raw[1] = 1;
  const result = finish(autoToneSteps(raw));
  assert.equal(result.assessment.safe, true);
  assert.ok(toneValue(0.6, result.settings) - toneValue(0.4, result.settings) < 0.3);
  assert.throws(() => finish(autoToneSteps(new Float32Array([NaN]))));
});
