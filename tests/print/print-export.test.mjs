import test from 'node:test';
import assert from 'node:assert/strict';
import { paintPrint, pngPrint, printName, svgPrint } from '../../src/print/print-export.js';

function recorder(width, height) {
  const draws = [];
  const canvas = { width, height };
  const ctx = {
    canvas,
    beginPath() {},
    moveTo() {},
    lineTo() {},
    fillRect(...args) {
      draws.push(['paper', this.fillStyle, ...args]);
    },
    arc(x, y, r) {
      draws.push(['mark', this.fillStyle, x, y, r]);
    },
    stroke() {
      draws.push(['mesh', this.strokeStyle, this.lineWidth]);
    },
    fill() {},
  };
  return { ctx, draws };
}

test('raster and vector prints share the same coordinates, mesh weight and orientation colors', () => {
  const { ctx, draws } = recorder(1600, 1200);
  const args = [
    new Float32Array([0.25, 0.5, 1, 0.75, 0.25, 1]),
    0.005,
    new Float32Array([0, 0, 1, 1]),
    800,
    true,
    new Uint8Array([1, 22, 33, 144, 155, 166]),
  ];
  paintPrint(ctx, ...args);
  assert.deepEqual(draws, [
    ['paper', '#141619', 0, 0, 1600, 1200],
    ['mesh', 'rgba(218,151,105,0.38)', 1.1],
    ['mark', 'rgb(1,22,33)', 400, 600, 8],
    ['mark', 'rgb(144,155,166)', 1200, 300, 8],
  ]);
  const svg = svgPrint(...args);
  assert.ok(svg.includes('fill="#141619"'));
  assert.ok(svg.includes('stroke="rgb(218,151,105)" stroke-opacity="0.38" stroke-width="1.1"'));
  assert.ok(svg.includes('fill="rgb(1,22,33)" cx="400" cy="600" r="8"'));
  assert.ok(svg.includes('fill="rgb(144,155,166)" cx="1200" cy="300" r="8"'));
});

test('batched monochrome paths carry every dot including the last partial batch', () => {
  const { ctx, draws } = recorder(400, 300);
  const dots = new Float32Array(2049 * 3);
  dots.set([0.5, 0.75, 1], dots.length - 3);
  paintPrint(ctx, dots, 0.01);
  assert.equal(draws.length, 2050);
  assert.deepEqual(draws.at(-1), ['mark', '#252521', 200, 225, 4]);
});

test('PNG has a fixed 4:3 sheet and releases it even when encoding fails', async (t) => {
  const { ctx, draws } = recorder(0, 0);
  let blob = new Blob(['test'], { type: 'image/png' });
  const sheet = Object.assign(ctx.canvas, {
    getContext: () => ctx,
    toBlob(callback, type) {
      assert.equal(type, 'image/png');
      callback(blob);
    },
  });
  const previous = globalThis.document;
  globalThis.document = { createElement: () => sheet };
  t.after(() => {
    if (previous === undefined) delete globalThis.document;
    else globalThis.document = previous;
  });
  for (const screen of [320, 1920]) {
    assert.equal(await pngPrint([0.5, 0.5, 1], 1 / 1024, null, screen), blob);
    assert.deepEqual(draws.at(-2), ['paper', '#faf9f3', 0, 0, 4096, 3072]);
    assert.deepEqual(draws.at(-1), ['mark', '#252521', 2048, 1536, 4]);
    assert.equal(sheet.width, 0);
  }
  blob = null;
  await assert.rejects(pngPrint([], 0.01), /encoding failed/);
  assert.equal(sheet.height, 0);
});

test('exports use the scene name and fall back to print', () => {
  assert.equal(printName('Cactus wren', 'svg'), 'bluenoise-cactus-wren.svg');
  assert.equal(printName('The tower', 'png'), 'bluenoise-the-tower.png');
  assert.equal(printName('', 'png'), 'bluenoise-print.png');
});
