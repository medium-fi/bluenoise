import assert from 'node:assert/strict';
import test from 'node:test';
import { dotTriangulation } from '../../src/print/voronoi.js';
import { orientationColors, OrientationPalette } from '../../src/print/orientation.js';
import { DotTimeline } from '../../src/print/presentation.js';
import { svgPrint } from '../../src/print/print-export.js';

test('sixfold colors agree with explicit Delaunay bond angles on a rectangular display', () => {
  let seed = 42;
  const rand = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 2 ** 32;
  const dots = Float32Array.from({ length: 240 }, (_, i) => (i % 3 === 2 ? 0.01 : rand()));
  const d = dotTriangulation(dots, 160, 90),
    rgb = orientationColors(d);
  for (let i = 0; i < 80; i++) {
    const neighbors = [...d.neighbors(i)],
      ang = neighbors.map(
        (j) =>
          6 *
          Math.atan2(d.points[2 * j + 1] - d.points[2 * i + 1], d.points[2 * j] - d.points[2 * i])
      );
    const x = ang.reduce((s, a) => s + Math.cos(a), 0) / ang.length,
      y = ang.reduce((s, a) => s + Math.sin(a), 0) / ang.length;
    const sat = ang.length >= 3 ? Math.hypot(x, y) : 0,
      h = ((Math.atan2(y, x) * 3) / Math.PI + 6) % 6,
      k = Math.floor(h),
      f = h - k;
    const v = 189,
      p = v * (1 - sat),
      q = v * (1 - sat * f),
      t = v * (1 - sat * (1 - f));
    const expected = [
      [v, t, p],
      [q, v, p],
      [p, v, t],
      [p, q, v],
      [t, p, v],
      [v, p, q],
    ][k];
    expected.forEach((a, c) => assert.ok(Math.abs(a - rgb[3 * i + c]) <= 0.501));
  }
});

test('empty and collinear clouds give neutral marks and light polarity stays visible', () => {
  for (const n of [0, 1, 2, 8]) {
    const dots = Float32Array.from({ length: n * 3 }, (_, k) => (k % 3 === 0 ? k / 40 : 0.1));
    const rgb = orientationColors(dotTriangulation(dots, 160, 120), true);
    assert.equal(rgb.length, n * 3);
    assert.ok(rgb.every((c) => c === 244));
  }
});

test('CPU sampling drops colors with expired tracks and SVG uses the matching RGB', () => {
  const timeline = new DotTimeline(),
    dots = new Float32Array([0.2, 0.2, 0.01, 0.8, 0.8, 0.01]);
  timeline.push(dots, Uint32Array.of(1, 2), 0, 0, 1);
  timeline.push(dots.subarray(3), Uint32Array.of(2), 20, 20, 1);
  const colors = Uint8Array.of(10, 20, 30, 40, 50, 60);
  assert.equal(timeline.sample(21, 0.01, colors).length, 6);
  const sample = timeline.sample(50, 0.01, colors);
  assert.deepEqual(Array.from(timeline.sampledColors), [10, 20, 30]);
  assert.match(
    svgPrint(sample, 0.01, null, 800, false, timeline.sampledColors),
    /fill="rgb\(10,20,30\)"/
  );
});

test('colors follow identity through compaction, retirement, and new arrivals', () => {
  const old = new OrientationPalette(Uint32Array.of(5, 9), Uint8Array.of(10, 20, 30, 40, 50, 60));
  const next = new OrientationPalette(Uint32Array.of(9, 11), Uint8Array.of(1, 2, 3, 4, 5, 6));
  assert.equal(next.forIds(next.ids, 189), next.rgb);
  assert.deepEqual(
    [...next.forIds(Uint32Array.of(11, 9, 5, 23), 189, old)],
    [4, 5, 6, 1, 2, 3, 10, 20, 30, 189, 189, 189]
  );
});
