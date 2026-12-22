import test from 'node:test';
import assert from 'node:assert/strict';
import { localMemory } from '../../src/mixing/local-bath.js';

function memory(old, next, positions) {
  const cols = old.length;
  function gridData(ink) {
    const micro = new Float64Array(64 * cols);
    const patches = ink.map((cells, i) => {
      micro.set(cells, i * 64);
      return { mass: cells.reduce((a, b) => a + b, 0) };
    });
    return { patches, micro };
  }
  const grid = { cols, rows: 1, w: 8, h: 8 };
  const engine = { activeCount: positions.length, points: positions.flatMap((x) => [x, 4]) };
  return Array.from(
    localMemory(grid, gridData(old), gridData(next), engine, new Float32Array(positions.length))
  );
}

test('unchanged and empty regions preserve the global velocity correlation', () => {
  const region = [[0.5, 0.25], [0], [1]];
  assert.deepEqual(memory(region, region, [0, 4, 8, 12, 16, 24]), [1, 1, 1, 1, 1, 1]);
});

test('a disjoint change refreshes the local velocity, including births and deaths', () => {
  const a = [[1], [0], [1]],
    b = [[0, 1], [1], [0]];
  assert.deepEqual(memory(a, b, [4, 12, 20]), [0, 0, 0]);
  assert.deepEqual(memory(b, a, [4, 12, 20]), [0, 0, 0]);
});

test('overlap is symmetric and the interpolated factor varies across tile boundaries', () => {
  const a = [[1], [1]],
    b = [[1], [0, 1]];
  const r = memory(a, b, [0, 4, 7, 8, 9, 12, 16]);
  assert.deepEqual(r, [1, 1, 0.625 ** 3, 0.5 ** 3, 0.375 ** 3, 0, 0]);
  assert.deepEqual(memory(a, b, [4, 8, 12]), memory(b, a, [4, 8, 12]));
  assert.deepEqual(memory([[1, 1]], [[1, 0]], [4]), [0.5 ** 3]);
});
