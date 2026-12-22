import test from 'node:test';
import assert from 'node:assert/strict';
import { runInNewContext } from 'node:vm';
import { bundleWorker } from '../../scripts/bundle.mjs';

test('production worker bundle executes reset and frame messages without module imports', async () => {
  const messages = [],
    pending = [];
  const self = {
    postMessage(message) {
      messages.push(message);
      pending.shift()?.(message);
    },
  };
  const { code } = await bundleWorker();
  runInNewContext(code, { self, performance, navigator: {} }, { timeout: 2000 });
  const send = (data) =>
    new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error('Worker did not respond')), 3000);
      pending.push((message) => {
        clearTimeout(timer);
        resolve(message);
      });
      self.onmessage({ data });
    });
  const ready = await send({
    type: 'reset',
    generation: 1,
    mode: 'transport',
    width: 16,
    height: 12,
    count: 32,
    seed: 42,
  });
  assert.equal(ready.type, 'ready');
  assert.equal(ready.gpuAvailable, false);
  const frame = await send({
    type: 'frame',
    generation: 1,
    trackIds: true,
    recycleGray: true,
    gray: new Float32Array(192).fill(0.5).buffer,
    settings: { mode: 'lloyd', ink: 1, cycles: 2 },
  });
  assert.equal(frame.type, 'frame');
  assert.equal(frame.backend, 'CPU');
  assert.ok(frame.dots.byteLength > 0);
  assert.ok(new Float32Array(frame.dots).every(Number.isFinite));
  assert.equal(frame.ids.byteLength / 4, frame.dots.byteLength / 12);
  assert.equal(frame.gray.byteLength, 192 * 4);
  assert.equal(messages.length, 2);
  assert.equal(frame.voronoi, undefined, 'Default frames do not construct or transfer a mesh');
  assert.equal(frame.colors, undefined);
  const palette = await send({
    type: 'orientation',
    dots: frame.dots,
    width: 16,
    height: 12,
    light: true,
  });
  assert.equal(palette.type, 'orientation');
  assert.equal(palette.colors.byteLength, frame.dots.byteLength / 4);
  const meshFrame = await send({
    type: 'frame',
    generation: 1,
    voronoi: true,
    orientation: true,
    gray: new Float32Array(192).fill(0.5).buffer,
    settings: { mode: 'lloyd', ink: 1, cycles: 2 },
  });
  assert.equal(meshFrame.type, 'frame');
  assert.ok(meshFrame.voronoi.byteLength > 0);
  assert.equal(meshFrame.colors.byteLength, meshFrame.dots.byteLength / 4);
  assert.ok(
    new Float32Array(meshFrame.voronoi).every((x) => Number.isFinite(x) && x >= 0 && x <= 1)
  );
  assert.ok(Number.isFinite(meshFrame.voronoiMs));
  const failed = await send({
    type: 'reset',
    generation: 2,
    mode: 'transport',
    width: -1,
    height: 12,
    count: 32,
  });
  assert.equal(failed.type, 'error');
  assert.equal(
    failed.generation,
    2,
    'Errors must identify their generation so a stale error cannot stop a newer reset'
  );
  const recovered = await send({
    type: 'reset',
    generation: 3,
    mode: 'transport',
    width: 16,
    height: 12,
    count: 32,
  });
  assert.equal(recovered.type, 'ready');
  assert.equal(recovered.generation, 3);
});

test('retained worker input survives buffer recycling, ink changes and invalidates on reset', async () => {
  const pending = [];
  const self = {
    postMessage(message, transfer = []) {
      pending.shift()(structuredClone(message, { transfer }));
    },
  };
  const { code } = await bundleWorker();
  runInNewContext(code, { self, performance, navigator: {} }, { timeout: 2000 });
  const send = (data) =>
    new Promise((resolve) => {
      pending.push(resolve);
      self.onmessage({ data });
    });
  await send({
    type: 'reset',
    generation: 1,
    mode: 'lloyd',
    width: 16,
    height: 12,
    count: 32,
    seed: 42,
  });
  const settings = { mode: 'lloyd', inputVersion: 7, ink: 1, cycles: 2 };
  const first = await send({
    type: 'frame',
    generation: 1,
    inputVersion: 7,
    cacheInput: true,
    recycleGray: true,
    gray: new Float32Array(192).fill(0.5).buffer,
    settings,
  });
  assert.equal(first.type, 'frame');
  assert.equal(first.gray.byteLength, 192 * 4);
  const again = await send({
    type: 'frame',
    generation: 1,
    inputVersion: 7,
    recycleGray: true,
    settings,
  });
  assert.equal(again.type, 'frame');
  assert.equal(again.gray, undefined, 'Retained storage must not be transferred away');
  assert.equal(again.dots.byteLength, first.dots.byteLength);
  let darker;
  for (let i = 0; i < 8; i++)
    darker = await send({
      type: 'frame',
      generation: 1,
      inputVersion: 7,
      settings: { ...settings, ink: 0.4 },
    });
  assert.ok(
    darker.dots.byteLength < first.dots.byteLength,
    'Cached luminance still responds to ink'
  );
  const missing = await send({ type: 'frame', generation: 1, inputVersion: 8, settings });
  assert.equal(missing.type, 'error');
  await send({
    type: 'reset',
    generation: 2,
    mode: 'lloyd',
    width: 16,
    height: 12,
    count: 32,
    seed: 42,
  });
  const stale = await send({ type: 'frame', generation: 2, inputVersion: 7, settings });
  assert.equal(stale.type, 'error');
});
