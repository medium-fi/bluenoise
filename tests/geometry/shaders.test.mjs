import test from 'node:test';
import assert from 'node:assert/strict';
import { cellShader } from '../../src/geometry/shaders/cells.js';
import { baoabShader } from '../../src/mixing/baoab-shader.js';

function operations(code) {
  assert.doesNotMatch(code, /undefined|NaN|\$\{/);
  const names = [...code.matchAll(/\bfn\s+(\w+)\s*\(/g)].map((m) => m[1]);
  const functions = new Set(names);
  assert.equal(functions.size, names.length);
  return functions;
}

test('fast and overflow passes integrate the same cell quantities', () => {
  const options = { densitySide: 128, neighborCapacity: 64, forceStopOffset: 8192 };
  const build = (fast) => cellShader(options, [2, 4, 8, 16, 32, 64, 128], fast);
  const fast = operations(build(true));
  assert.deepEqual(fast, operations(build(false)));
  for (const name of [
    'build',
    'integrate',
    'densityUp128',
    'initializeSoftCG',
    'boundaryAndLine',
  ])
    assert.ok(fast.has(name), name);
});

test('cell and thermal kernels share the stop and partial-update offsets', () => {
  const offset = 8192;
  const thermal = baoabShader(offset);
  const cells = cellShader(
    { densitySide: 8, neighborCapacity: 64, forceStopOffset: offset },
    [2, 4, 8],
    true
  );
  const kernels = operations(thermal);
  for (const name of ['begin', 'finish', 'refresh', 'repair', 'recenter', 'linearMass'])
    assert.ok(kernels.has(name), name);
  for (const shader of [thermal, cells]) {
    assert.ok(shader.includes('work[8192u]'));
    assert.ok(shader.includes('8194u'));
  }
});
