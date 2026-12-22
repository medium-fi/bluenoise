import test from 'node:test';
import assert from 'node:assert/strict';
import { ContinuousEngine } from '../../src/geometry/quality.js';
import { SpacetimeStippler } from '../../src/mixing/spacetime-transport.js';

test('partial removal ranking preserves the original population choices and compaction', async () => {
  for (const ties of [false, true]) {
    const e = new ContinuousEngine(64, 48, 1200, 42);
    e.prepare(new Float32Array(64 * 48));
    const raw = new Float32Array(e.activeCount * 4);
    for (let i = 0; i < e.activeCount; i++) raw[4 * i] = ties ? i % 4 : ((i * 773) % 1201) / 1201;
    const originalIds = [...e.ids],
      expectedIds = [...e.ids],
      originalPoints = e.points.slice();
    const limit = Math.ceil(e.count * 0.025);
    const removed = Array.from({ length: e.activeCount }, (_, i) => i)
      .sort((a, b) => raw[4 * a] - raw[4 * b])
      .slice(0, limit)
      .sort((a, b) => b - a);
    let count = e.activeCount;
    for (const index of removed) expectedIds[index] = expectedIds[--count];
    const solver = new SpacetimeStippler(e, {
      setCount(value) {
        assert.equal(value, count);
      },
    });
    solver.target = e.totalMass / e.activeCount;
    solver.measure = async () => new Float32Array(e.activeCount * 4);
    const result = await solver.resize(raw, e.activeCount - 100);
    assert.equal(result.deaths, limit);
    assert.equal(result.births, 0);
    assert.deepEqual([...e.ids.subarray(0, count)], expectedIds.slice(0, count));
    for (let i = 0; i < count; i++) {
      const previous = originalIds.indexOf(e.ids[i]);
      assert.equal(e.points[2 * i], originalPoints[2 * previous]);
      assert.equal(e.points[2 * i + 1], originalPoints[2 * previous + 1]);
    }
    assert.deepEqual(solver.anchors, e.points.slice(0, count * 2));
  }
});
