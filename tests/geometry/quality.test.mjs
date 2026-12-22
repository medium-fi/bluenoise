import test from 'node:test';
import assert from 'node:assert/strict';
import { SpatialIndex, random } from '../../src/geometry/engine.js';
import { ContinuousEngine, boundaryFraction } from '../../src/geometry/quality.js';
test('two nearest power sites match exhaustive search with large signed weights', () => {
  const r = random(8),
    p = Float32Array.from({ length: 400 }, () => r() * 64),
    w = Float64Array.from({ length: 200 }, () => (r() - 0.5) * 300),
    index = new SpatialIndex(64, 64, 200),
    out = new Float64Array(4);
  index.build(p, w);
  for (let q = 0; q < 200; q++) {
    const x = r() * 64,
      y = r() * 64;
    const all = Array.from(w, (_, i) => ({
      i,
      d: (x - p[i * 2]) ** 2 + (y - p[i * 2 + 1]) ** 2 - w[i],
    })).sort((a, b) => a.d - b.d || a.i - b.i);
    index.nearestPair(x, y, out);
    assert.equal(out[0], all[0].i);
    assert.equal(out[1], all[1].i);
  }
});
test('incremental grid insertion matches rebuilding the index', () => {
  const r = random(9),
    p = Float32Array.from({ length: 200 }, () => r() * 64),
    w = Float64Array.from({ length: 100 }, () => r() * 50),
    a = new SpatialIndex(64, 64, 100),
    b = new SpatialIndex(64, 64, 100);
  a.build(p, w, 10);
  for (let i = 10; i < 100; i++) {
    a.insert(i);
    b.build(p, w, i + 1);
    for (let q = 0; q < 5; q++) {
      const x = r() * 64,
        y = r() * 64;
      assert.equal(a.nearest(x, y), b.nearest(x, y));
    }
  }
});
test('fractional boundary integration conserves mass and first moments', () => {
  const e = new ContinuousEngine(64, 48, 300, 42),
    g = Float32Array.from({ length: 64 * 48 }, (_, i) => 0.1 + (0.8 * (i % 64)) / 64);
  e.prepare(g);
  e.accumulateContinuous();
  let mass = 0,
    x = 0,
    y = 0;
  for (let i = 0; i < g.length; i++) {
    const rho = e.density[i];
    mass += rho;
    x += ((i % 64) + 0.5) * rho;
    y += (Math.floor(i / 64) + 0.5) * rho;
  }
  const sum = (a) => a.reduce((x, y) => x + y, 0);
  assert.ok(Math.abs(sum(e.bm) - mass) < 1e-8);
  assert.ok(Math.abs(sum(e.bx) - x) < 1e-8);
  assert.ok(Math.abs(sum(e.by) - y) < 1e-8);
  assert.equal(boundaryFraction(0, 4), 0.5);
  assert.ok(boundaryFraction(0.001, 4) < 0.5);
  assert.equal(boundaryFraction(100, 4), 0);
});
test('continuous solver settles a uniform frame without varying dot size', () => {
  const e = new ContinuousEngine(64, 48, 300, 42),
    g = new Float32Array(64 * 48).fill(0.4);
  e.process(g);
  const initial = e.measureContinuous();
  let points;
  for (let i = 0; i < 30; i++) points = e.process(g);
  const final = e.measureContinuous();
  assert.ok(final.capacityRms < initial.capacityRms * 0.5);
  assert.ok(final.transportCost < initial.transportCost);
  for (let i = 0; i < points.length; i += 3) {
    assert.ok(Number.isFinite(points[i]));
    assert.equal(points[i + 2], points[2]);
  }
});
test('two sites sharing one pixel keep distinct fractional centroids', () => {
  const e = new ContinuousEngine(4, 4, 2, 42);
  e.activeCount = 2;
  e.totalMass = 1;
  e.density[5] = 1;
  e.points.set([1.4, 1.5, 1.6, 1.5]);
  for (let frame = 0; frame < 30; frame++) e.tidy({ cycles: 2 });
  assert.ok(e.points[2] - e.points[0] > 0.6, 'Shared-pixel sites collapsed');
  assert.ok(e.metrics.capacityRms < 1e-6, 'Equal portions lost mass balance');
  assert.ok(Math.abs((e.points[0] + e.points[2]) / 2 - 1.5) < 1e-6, 'Pair centroid drifted');
});
test('a vanished dark-region cell recovers locally without moving or changing identity', () => {
  const make = (shift) => {
    const e = new ContinuousEngine(16, 12, 32, 42);
    e.process(new Float32Array(192).fill(0.4));
    e.powers[0] -= 10000;
    for (let i = 0; i < e.activeCount; i++) e.powers[i] += shift;
    const id = e.ids[0],
      position = e.points.slice(0, 2),
      old = e.powers[0];
    for (let frame = 0; frame < 12; frame++) {
      e.mass[0] = 0;
      e.finish();
    }
    assert.equal(e.ids[0], id);
    assert.deepEqual(e.points.slice(0, 2), position);
    assert.ok(e.powers[0] > old + 100);
    assert.equal(e.metrics.recoveredCells, 1);
    return e;
  };
  const a = make(0),
    b = make(-500);
  assert.ok(
    Math.abs(a.powers[0] - b.powers[0] - 500) < 1e-8,
    'Recovery depends on arbitrary weight gauge'
  );
});
