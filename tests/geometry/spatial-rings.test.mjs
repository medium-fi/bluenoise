import test from 'node:test';
import assert from 'node:assert/strict';
import { SpatialIndex } from '../../src/geometry/engine.js';

test('perimeter searches cover clipped rings and empty regions with signed weights', () => {
  for (const [width, height] of [
    [100, 7],
    [7, 100],
    [100, 100],
  ]) {
    const points = new Float32Array([
      width * 0.4,
      height * 0.4,
      width * 0.6,
      height * 0.6,
      width * 0.4,
      height * 0.6,
      width * 0.6,
      height * 0.4,
    ]);
    for (const powers of [
      null,
      new Float64Array([100, -100, 23, -19]),
      new Float64Array([-300, -500, -377, -419]),
    ]) {
      // Many empty grid buckets around a small supported cluster.
      const index = new SpatialIndex(width, height, 2048);
      index.build(points, powers, 4);
      for (const x of [0, 0.1, width * 0.5, width - 0.1, width])
        for (const y of [0, 0.1, height * 0.5, height - 0.1, height]) {
          const expected = Array.from({ length: 4 }, (_, i) => ({
            i,
            d: (x - points[2 * i]) ** 2 + (y - points[2 * i + 1]) ** 2 - (powers?.[i] ?? 0),
          })).sort((a, b) => a.d - b.d || a.i - b.i);
          const nearest = index.nearest(x, y),
            pair = index.nearestPair(x, y, new Float64Array(4));
          assert.equal(expected.find((value) => value.i === nearest).d, expected[0].d);
          assert.deepEqual(
            [...pair],
            [expected[0].i, expected[1].i, expected[0].d, expected[1].d]
          );
        }
    }
  }
});
