import test from 'node:test';
import assert from 'node:assert/strict';
import { fitColorMix, colorMixAt, rgbaToGray, NATURAL_MIX } from '../../src/studio/color-mix.js';
const pixels = (colors, n = 4096) =>
  Uint8ClampedArray.from({ length: n * 4 }, (_, i) =>
    i % 4 === 3 ? 255 : colors[Math.floor(i / 4) % colors.length][i % 4]
  );
const gray = (rgba, w) => rgbaToGray(rgba, new Float32Array(rgba.length / 4), w);

test('color separation recovers several near-equal-luma color boundaries', () => {
  for (const pair of [
    [
      [220, 75, 50],
      [60, 120, 75],
    ],
    [
      [200, 80, 30],
      [30, 130, 35],
    ],
    [
      [50, 100, 230],
      [100, 100, 83],
    ],
  ]) {
    const rgba = pixels(pair),
      fit = fitColorMix(rgba),
      before = gray(rgba),
      after = gray(rgba, fit.weights);
    assert.ok(Math.abs(before[0] - before[1]) < 0.001);
    assert.ok(Math.abs(after[0] - after[1]) > 0.03);
    assert.deepEqual(fitColorMix(rgba), fit);
  }
});
test('neutral ramps, flat colors and empty captures do not invent separation', () => {
  for (const rgba of [
    new Uint8Array(),
    pixels([[230, 50, 70]]),
    pixels(Array.from({ length: 256 }, (_, i) => [i, i, i])),
  ]) {
    assert.deepEqual(fitColorMix(rgba).weights, NATURAL_MIX);
  }
});
test('learned mixes preserve the gray axis, endpoints, convexity and the global shift bound', () => {
  let state = 42;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
  for (let k = 0; k < 40; k++) {
    const rgba = pixels(
      Array.from({ length: 32 }, () => [random() * 255, random() * 255, random() * 255])
    );
    const fit = fitColorMix(rgba);
    assert.ok(Math.abs(fit.meanShift) <= 0.015 + 1e-10);
    assert.ok(fit.weights.every((w) => w >= -1e-14 && w <= 1));
    assert.ok(Math.abs(fit.weights.reduce((a, b) => a + b) - 1) < 1e-14);
    const axis = pixels(Array.from({ length: 256 }, (_, i) => [i, i, i]));
    assert.deepEqual(gray(axis, fit.weights), gray(axis));
    const corners = pixels(
      Array.from({ length: 8 }, (_, i) => [i & 1 ? 255 : 0, i & 2 ? 255 : 0, i & 4 ? 255 : 0])
    );
    const a = gray(corners),
      b = gray(corners, fit.weights);
    for (let i = 0; i < a.length; i++)
      assert.ok(Math.abs(a[i] - b[i]) <= 0.0800001 && b[i] >= 0 && b[i] <= 1);
    assert.deepEqual(colorMixAt(fit, 0), NATURAL_MIX);
    const half = gray(rgba, colorMixAt(fit, 0.5)),
      natural = gray(rgba),
      full = gray(rgba, fit.weights);
    for (let i = 0; i < half.length; i++)
      assert.ok(Math.abs(half[i] - (natural[i] + full[i]) / 2) < 1e-7);
  }
});
test('a held mix gives identical values after pixel motion or changed scene composition', () => {
  const a = [220, 75, 50],
    b = [60, 120, 75],
    fit = fitColorMix(pixels([a, b]));
  const moved = gray(pixels([b, a, b, b]), fit.weights),
    original = gray(pixels([a, b]), fit.weights);
  assert.equal(moved[0], original[1]);
  assert.equal(moved[1], original[0]);
  assert.equal(moved[3], original[1]);
});
test('mix fitting is sample-bounded and rejects inconsistent buffers or strengths', () => {
  assert.equal(
    fitColorMix(
      pixels(
        [
          [10, 20, 30],
          [20, 30, 40],
        ],
        20000
      )
    ).samples,
    16384
  );
  assert.throws(() => fitColorMix(new Uint8Array(3)));
  assert.throws(() => rgbaToGray(new Uint8Array(8), new Float32Array(1)));
  for (const amount of [-1, NaN, 2]) assert.throws(() => colorMixAt(null, amount));
});
