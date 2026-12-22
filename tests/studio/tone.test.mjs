import test from 'node:test';
import assert from 'node:assert/strict';
import { ToneMapper, TONE_KEYS, toneValue } from '../../src/studio/tone.js';
import { svgPrint } from '../../src/print/print-export.js';
import { random } from '../../src/geometry/engine.js';

test('neutral tone preserves input bits; light interpretation complements density', () => {
  const tone = new ToneMapper(),
    raw = new Float32Array([0, 0.01, 0.2, 0.5, 0.8, 0.99, 1]);
  assert.deepEqual(tone.apply(raw.slice()), raw);
  const light = tone.apply(raw.slice(), true);
  for (let i = 0; i < raw.length; i++) assert.ok(Math.abs(1 - light[i] - raw[i]) < 4e-8);
  assert.equal(light[0], 1);
  assert.equal(light.at(-1), 0);
});
test('exposure is measured in linear-light stops and tonal controls move the intended ranges', () => {
  const x = 0.3,
    linear = ((x + 0.055) / 1.055) ** 2.4;
  assert.ok(
    Math.abs(toneValue(x, { exposure: 1 }) - (1.055 * (2 * linear) ** (1 / 2.4) - 0.055)) < 1e-12
  );
  assert.ok(toneValue(0.1, { shadows: 80 }) - 0.1 > toneValue(0.9, { shadows: 80 }) - 0.9);
  assert.ok(toneValue(0.9, { highlights: 80 }) - 0.9 > toneValue(0.1, { highlights: 80 }) - 0.1);
  assert.equal(toneValue(0.5, { contrast: 100 }), 0.5);
  assert.ok(toneValue(0.25, { contrast: 100 }) < 0.25);
  assert.ok(toneValue(0.75, { contrast: 100 }) > 0.75);
  assert.equal(toneValue(0, { blacks: 100 }), 0.15);
  assert.equal(toneValue(1, { whites: -100 }), 0.8);
});
test('all extreme/random tone combinations stay finite, bounded and monotone', () => {
  const rng = random(93),
    cases = [];
  for (let bits = 0; bits < 64; bits++)
    cases.push(
      Object.fromEntries(
        TONE_KEYS.map((key, i) => [
          key,
          (bits & (1 << i) ? 1 : -1) * (key === 'exposure' ? 3 : 100),
        ])
      )
    );
  for (let i = 0; i < 100; i++)
    cases.push(
      Object.fromEntries(
        TONE_KEYS.map((key) => [key, (rng() * 2 - 1) * (key === 'exposure' ? 3 : 100)])
      )
    );
  for (const settings of cases) {
    const tone = new ToneMapper();
    tone.set(settings);
    let previous = -Infinity;
    for (let i = 0; i <= 1000; i++) {
      const value = tone.map(i / 1000);
      assert.ok(Number.isFinite(value) && value >= 0 && value <= 1);
      assert.ok(value >= previous - 1e-8);
      previous = value;
    }
  }
});
test('histogram totals and endpoints describe adjusted luminance, independent of print polarity', () => {
  const tone = new ToneMapper(),
    raw = new Float32Array([0, 0, 0.25, 0.5, 0.75, 1, 1, 1]);
  const stats = tone.histogram(raw);
  assert.equal(stats.black, 2 / 8);
  assert.equal(stats.white, 3 / 8);
  assert.equal(
    tone.sourceBins.reduce((a, b) => a + b),
    raw.length
  );
  assert.deepEqual(tone.sourceBins, tone.adjustedBins);
  const original = raw.slice();
  tone.apply(raw.slice(), true);
  assert.deepEqual(raw, original);
  tone.set({ blacks: 100, whites: -100 });
  tone.histogram(raw);
  assert.equal(tone.stats.black, 0);
  assert.equal(tone.stats.white, 0);
  assert.equal(
    tone.adjustedBins.reduce((a, b) => a + b),
    raw.length
  );
  assert.throws(() => tone.set({ exposure: Infinity }));
  assert.throws(() => tone.set({ contrast: 101 }));
});
test('vector exports use the selected ink/light palette', () => {
  const dots = new Float32Array([0.5, 0.5, 0.01]);
  const light = svgPrint(dots, 0.01, null, 1600, true),
    ink = svgPrint(dots, 0.01);
  assert.ok(light.includes('fill="#141619"'));
  assert.ok(light.includes('fill="#efede5"'));
  assert.ok(ink.includes('fill="#faf9f3"'));
  assert.ok(ink.includes('fill="#252521"'));
});
