import test from 'node:test';
import assert from 'node:assert/strict';
import { MassPriority } from '../../src/mixing/mass-priority.js';
test('lazy mass priority exactly reproduces stable sorting including tied and negative masses', () => {
  let seed = 7;
  const random = () => (seed = (1664525 * seed + 1013904223) >>> 0) / 2 ** 32,
    queue = new MassPriority();
  for (const count of [0, 1, 2, 3, 32, 33, 511, 4096, 65536])
    for (const ties of [true, false]) {
      const raw = new Float32Array(4 * count);
      for (let i = 0; i < count; i++)
        raw[4 * i] = ties ? Math.floor(random() * 7) - 3 : random() * 10 - 1;
      const before = raw.slice(),
        expected = Array.from({ length: count }, (_, i) => i).sort(
          (a, b) => raw[4 * b] - raw[4 * a]
        );
      queue.reset(raw, count);
      const prefix = expected.slice(0, Math.min(7, count));
      assert.deepEqual(
        prefix.map(() => queue.pop()),
        prefix
      );
      assert.deepEqual([...queue], expected.slice(prefix.length));
      assert.deepEqual(raw, before);
      assert.equal(queue.pop(), -1);
    }
});
test('reset discards unconsumed parents and reuses capacity without changing ordering', () => {
  const queue = new MassPriority(),
    a = new Float32Array([2, 0, 0, 0, 5, 0, 0, 0, 2, 0, 0, 0]);
  queue.reset(a, 3);
  assert.equal(queue.pop(), 1);
  const memory = queue.heap;
  queue.reset(a, 2);
  assert.equal(queue.heap, memory);
  assert.deepEqual([...queue], [1, 0]);
  assert.throws(() => queue.reset(new Float32Array([NaN, 0, 0, 0]), 1), /Nonfinite/);
});
