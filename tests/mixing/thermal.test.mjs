import test from 'node:test';
import assert from 'node:assert/strict';
import { inkCoverage, baoabParameters, overlapBath } from '../../src/mixing/baoab-state.js';
import { EscortedBAOAB } from '../../src/mixing/escorted-baoab.js';
import { ContinuousEngine } from '../../src/geometry/quality.js';

test('temperature calibration is exposure invariant and cancels blank padding in the energy scale', () => {
  for (const level of [0.03, 0.5, 1]) {
    const area = 32 * 24,
      pixels = area / 4;
    const f = inkCoverage(level * pixels, level * level * pixels, area);
    assert.ok(Math.abs(f - 0.25) < 1e-12);
    assert.ok(Math.abs(1 / (area * f) - 1 / pixels) < 1e-12);
    assert.ok(Math.abs(inkCoverage(level * area, level * level * area, area) - 1) < 1e-12);
  }
  assert.equal(inkCoverage(0, 0, 128), 0);
});

test('the external refresh preserves the prescribed Maxwell variance and composes across substeps', () => {
  for (const change of [0, 4, 12, 20]) {
    for (const n of [1, 2, 4]) {
      const p = baoabParameters(128, 96, 1024, 10, {
        stepFactor: 0.35 / n,
        temperature: 0.002,
        friction: 0.12,
      });
      const original = p.decay;
      overlapBath(p, 10, 10, change, n);
      assert.ok(Math.abs(p.decay ** n - original ** n * (1 - change / 20)) < 1e-12);
      assert.ok(Math.abs(p.temperature * p.decay ** 2 + p.noise ** 2 - p.temperature) < 1e-15);
    }
  }
});

test('a changed source forgets old dual guesses while a held frame keeps them', () => {
  const engine = new ContinuousEngine(32, 24, 64, 7);
  const s = new EscortedBAOAB(engine, {});
  const image = new Float32Array(768).fill(1);
  image.fill(0, 0, 384);
  engine.prepare(image, {});
  s.ready = true;
  engine.powers.fill(1);
  s.parameters = baoabParameters(32, 24, 32, 384, {});
  const settings = s.thermalSettings({ mixing: { temperature: 0.004 } }, true);
  assert.equal(settings.mixing.temperature, 0.002);
  s.configureBath(384, 1);
  assert.equal(engine.powers[0], 0);
  engine.prepare(image, {});
  engine.powers.fill(1);
  s.configureBath(384, 1);
  assert.equal(engine.powers[0], 1);
  assert.equal(s.thermalSettings({}, false).mixing.temperature, 0.0015);
});

test('the extended heat control accepts its upper limit and rejects larger requests', () => {
  const options = (temperature) => baoabParameters(512, 384, 12288, 98304, { temperature });
  assert.equal(options(0.0075).temperature, 0.0075);
  assert.throws(() => options(0.0076), /Invalid mixing parameters/);
});

function recoveryProbe() {
  const writes = [];
  const queue = {
    writeBuffer(buffer, offset, values) {
      writes.push(Array.from(values));
    },
  };
  const gpu = { adaptiveForces: true, device: { queue }, forceStopOffset: 0 };
  const engine = new ContinuousEngine(32, 24, 64, 7);
  const solver = new EscortedBAOAB(engine, gpu);
  solver.liveTransport = false;
  solver.work = { extraForceBatches: 0, forceRepairs: 0 };
  solver.ready = true;
  return { solver, writes, gpu, engine };
}

test('the first held update uses the centroid, then resumes weight extrapolation', async () => {
  const { solver, writes, engine } = recoveryProbe();
  solver.solve = async () => {
    solver.diagnostics = { residualRms: 0, residualMax: 0 };
  };
  solver.parameters = baoabParameters(32, 24, 32, 384, {});
  solver.hasWeightHistory = true;
  for (const change of [12, 0, 0]) {
    engine.densityChange = change;
    solver.configureBath(384, 1);
    await solver.force('step');
  }
  assert.deepEqual(
    writes.filter((v) => v.length === 8).map((v) => v[5]),
    [0, -1, 1]
  );
});

test('weight recovery repeats only the closing kick and fails closed on a bad cell', async () => {
  const { solver, gpu } = recoveryProbe();
  const calls = [];
  solver.solve = async (kind, rounds, rate, reuse) => {
    calls.push([kind, rounds, reuse]);
    solver.diagnostics = { residualRms: 0.0001, residualMax: 0.0101 };
  };
  solver.repairWeights = async (kick) => assert.equal(kick, true);
  await assert.rejects(solver.force('step'), /force did not converge/);
  assert.equal(gpu.inForce, false);
  assert.equal(solver.hasWeightHistory, false);
  assert.equal(solver.work.forceRepairs, 1);
  assert.deepEqual(calls, [
    ['step', undefined, undefined],
    ...[8, 12, 12, 12].map((rounds) => ['repair', rounds, true]),
  ]);
});

async function traceSolve(kind, rounds, { changed = false, count = 32, driven = false } = {}) {
  const { solver, gpu, engine } = recoveryProbe();
  const commands = [];
  const encoder = {
    copyBufferToBuffer() {},
    beginComputePass() {
      return {
        setBindGroup() {},
        setPipeline(name) {
          if (!name.startsWith('block')) commands.push(name);
        },
        dispatchWorkgroups() {},
        end() {},
      };
    },
    finish() {
      throw Error('end of trace');
    },
  };
  gpu.cachedGeometryValid = true;
  gpu.geometry = () => commands.push('geometry');
  gpu.setParams = () => {};
  gpu.device.pushErrorScope = () => {};
  gpu.device.createCommandEncoder = () => encoder;
  solver.pipelines = new Proxy({}, { get: (_, name) => name });
  solver.parameters = baoabParameters(32, 24, 32, 384, {});
  solver.driven = driven;
  engine.activeCount = count;
  if (changed) solver.sourceMemory = new Float32Array(count);
  await assert.rejects(solver.solve(kind, rounds, 1, kind === 'repair'), /end of trace/);
  return commands;
}

test('recovery reclips all cells before testing convergence or applying a force', async () => {
  assert.deepEqual(await traceSolve('repair', 8, { changed: true }), [
    'startPatch',
    ...Array(6).fill(['weights', 'linearMass', 'geometry']).flat(),
    'weights',
    'completePatch',
    'geometry',
    'assess',
    'weights',
    'geometry',
    'repair',
  ]);
});

test('a source move gets three position corrections and a full solve at the final positions', async () => {
  assert.deepEqual(await traceSolve('step', 2, { changed: true }), [
    'begin',
    'geometry',
    ...Array(3).fill(['weights', 'geometry', 'recenter', 'geometry']).flat(),
    'assess',
    'weights',
    'geometry',
    'assess',
    'weights',
    'geometry',
    'finish',
  ]);
});

test('held sources, refreshes, singleton and pair maps skip the position correction', async () => {
  for (const commands of [
    await traceSolve('step', 2),
    await traceSolve('refresh', 4, { changed: true }),
    await traceSolve('step', 4, { changed: true, count: 1 }),
    await traceSolve('step', 4, { changed: true, count: 2 }),
  ])
    assert.ok(!commands.includes('recenter'));
});

test('only the first substep consumes the source memory', async () => {
  const { solver, writes, engine } = recoveryProbe();
  engine.densityChange = 1;
  solver.sourceMemory = new Float32Array(32);
  solver.solve = async () => {
    solver.diagnostics = { residualRms: 0, residualMax: 0 };
  };
  await solver.force('step');
  await solver.force('step');
  assert.deepEqual(
    writes.filter((a) => a.length === 8).map((a) => a[5]),
    [-2, 0]
  );
});

test('live transport uses four clips and translates only the last partition', async () => {
  assert.deepEqual(await traceSolve('step', 4, { changed: true, driven: true }), [
    'begin',
    'geometry',
    'weights',
    'recenter',
    'geometry',
    'weights',
    'recenter',
    'geometry',
    'weights',
    'geometry',
    'recenter',
    'finish',
  ]);
});

test('the first held step restores the force tests after live transport', async () => {
  const { solver, engine, writes } = recoveryProbe();
  engine.activeCount = 32;
  solver.liveTransport = true;
  solver.sourceMemory = new Float32Array(32);
  const calls = [];
  solver.solve = async (kind) => {
    calls.push([kind, solver.driven]);
    solver.diagnostics = solver.driven ? { driven: true } : { residualRms: 0, residualMax: 0 };
  };
  engine.densityChange = 1;
  await solver.force('step');
  assert.equal(solver.sourceMemory, null);
  engine.densityChange = 0;
  await solver.force('refresh');
  await solver.force('step');
  assert.deepEqual(calls, [
    ['step', true],
    ['refresh', false],
    ['step', false],
  ]);
  assert.deepEqual(
    writes.filter((v) => v.length === 8).map((v) => v[5]),
    [-3, -1, -1]
  );
});

test('prediction follows IDs, respects stationary ink, and bounds reversals', () => {
  const { solver, engine } = recoveryProbe();
  engine.activeCount = 4;
  engine.ids.set([3, 2, 1, 10]);
  engine.points.set([8, 9, 7, 7, 6, 5, 4, 3]);
  solver.ids = Uint32Array.of(1, 2, 3, 4);
  solver.sites = Float32Array.of(6, 5, 0, 0, 7, 7, 0, 0, 8, 9, 0, 0, 5, 6, 0, 0);
  solver.history = Float32Array.of(5.875, 5, 3, 7, 20, 9, 3, 2);
  solver.sourceMemory = Float32Array.of(0, 1, 0, 0);
  solver.predictMotion();
  assert.ok(Math.abs(engine.points[0] - 7.775) < 1e-6);
  assert.ok(Math.abs(engine.points[4] - 6.1125) < 1e-6);
  assert.deepEqual(Array.from(engine.points.slice(2, 4)), [7, 7]);
  assert.deepEqual(Array.from(engine.points.slice(6, 8)), [4, 3]);
  assert.deepEqual(Array.from(solver.history), [8, 9, 7, 7, 6, 5, 4, 3]);
  engine.activeCount = 0;
  solver.rememberSource({});
  assert.equal(solver.history, null);
});

test('multiple substeps and analytic pairs use the certified force path', async () => {
  const { solver, engine } = recoveryProbe();
  solver.liveTransport = true;
  solver.solve = async () => {
    assert.equal(solver.driven, false);
    solver.diagnostics = { residualRms: 0, residualMax: 0 };
  };
  for (const [n, substeps] of [
    [32, 2],
    [2, 1],
    [1, 1],
  ]) {
    engine.activeCount = n;
    solver.substeps = substeps;
    solver.sourceMemory = new Float32Array(n);
    await solver.force('step');
  }
});

test('a held studio image advances two ordinary samples with consecutive noise counters', async () => {
  const { solver, engine, gpu } = recoveryProbe();
  const image = new Float32Array(768).fill(0.5);
  engine.prepare(image, { inputVersion: 1 });
  const n = engine.activeCount;
  solver.liveTransport = true;
  solver.forceValid = true;
  solver.ids = engine.ids.slice(0, n);
  solver.sites = new Float32Array(n * 4);
  solver.moments = new Float32Array(n * 4);
  solver.coverage = 1;
  solver.rememberSource = () => {};
  gpu.setCount = () => {};
  gpu.upload = () => {};
  const calls = [];
  solver.force = async (kind) => {
    calls.push([kind, solver.step]);
    solver.diagnostics = { residualRms: 0, residualMax: 0, capacityRms: 0 };
  };
  const run = async (frozen, mixing) => {
    calls.length = 0;
    await solver.process(image, { inputVersion: 1, frozen, mixing });
    return engine.metrics.mixing;
  };
  const h = 0.35 / Math.sqrt(n);
  const pair = await run(true);
  assert.deepEqual(calls, [
    ['step', 0],
    ['step', 1],
  ]);
  assert.equal(pair.stepSize, h);
  assert.equal(pair.simulationTime, 2 * h);
  assert.equal(pair.baoabSteps, 2);
  assert.equal((await run(false)).baoabSteps, 1);
  assert.equal((await run(true, { stepFactor: 0.35 })).baoabSteps, 1);
  solver.driven = true;
  assert.equal((await run(true)).baoabSteps, 1);
  assert.deepEqual(calls, [
    ['refresh', 4],
    ['step', 4],
  ]);
  solver.substeps = 3;
  const sub = await run(true);
  assert.equal(sub.baoabSteps, 3);
  assert.equal(sub.stepSize, 0.35 / 3 / Math.sqrt(n));
});
