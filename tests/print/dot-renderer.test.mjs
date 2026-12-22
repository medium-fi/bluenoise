import test from 'node:test';
import assert from 'node:assert/strict';
import { createDotRenderer, printBufferSize } from '../../src/print/dot-renderer.js';

const box = (width, left = 0, top = 0) => ({
  width,
  left,
  top,
  right: left + width,
  bottom: top + width * 0.75,
});

test('Paper does not resample 1600 × 1200 onto a 1556 × 1167 display', () => {
  assert.deepEqual(printBufferSize(box(778), 2, 1600, 4618), [1556, 1167]);
  // The same width can cover a different number of rows at a fractional origin.
  assert.deepEqual(
    printBufferSize(box(790.7265625, 244.6328125, 64.71875), 2, 1972, 4618),
    [1582, 1187]
  );
});

test('both axes use the same whole sample count through resizing and browser zoom', () => {
  for (const dpr of [1, 1.25, 1.5, 2, 3]) {
    for (const preferred of [1600, 1972, 2250]) {
      for (const width of [315, 506.5, 689.25, 778, 800, 908.75, 1348]) {
        const [w, h] = printBufferSize(box(width), dpr, preferred, 4618);
        const scale = w / Math.round(width * dpr);
        assert.ok(scale === 1 || scale === 2);
        assert.equal(h, scale * Math.round(width * 0.75 * dpr));
      }
    }
  }
  assert.deepEqual(printBufferSize(box(432), 2, 1600, 4618), [1728, 1296]);
  assert.deepEqual(printBufferSize(box(1200), 1, 1600, 2048), [1200, 900]);
});

test('detached proofs keep their requested size and very large displays respect the GPU cap', () => {
  assert.deepEqual(printBufferSize(box(0), 2, 1536, 4618), [1536, 1152]);
  assert.deepEqual(printBufferSize(box(3200), 2, 1600, 4096), [4096, 3072]);
});

test('a height-only pixel change resizes even a paused Canvas print', () => {
  let top = 0;
  const canvas = {
    width: 0,
    height: 0,
    getBoundingClientRect: () => box(781, 0, top),
    getContext: (type) => (type === '2d' ? { canvas, fillRect() {} } : null),
  };
  const draw = createDotRenderer(canvas, () => 0.001);
  draw([]);
  assert.deepEqual([canvas.width, canvas.height], [1562, 1172]);
  top = 0.6;
  draw([]);
  assert.deepEqual([canvas.width, canvas.height], [1562, 1170]);
});
