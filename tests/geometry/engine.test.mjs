import test from 'node:test';
import assert from 'node:assert/strict';
import { poissonPoints, SpatialIndex, StippleEngine, random } from '../../src/geometry/engine.js';

test('Poisson seeds have exact budget, cover the domain, and enforce separation', () => {
  const points = poissonPoints(64, 48, 200),
    radius = Math.sqrt((64 * 48) / 200) * 0.7;
  assert.equal(points.length, 400);
  const quadrants = [0, 0, 0, 0];
  for (let i = 0; i < 200; i++) {
    const x = points[i * 2],
      y = points[i * 2 + 1];
    assert.ok(x >= 0 && x < 64 && y >= 0 && y < 48);
    quadrants[(x >= 32 ? 1 : 0) + (y >= 24 ? 2 : 0)]++;
    for (let j = 0; j < i; j++)
      assert.ok(Math.hypot(x - points[j * 2], y - points[j * 2 + 1]) >= radius - 1e-4);
  }
  quadrants.forEach((n) => assert.ok(n > 30 && n < 70));
});

test('spatial nearest-neighbor queries match brute force, including edges and holes', () => {
  const rng = random(17),
    points = new Float32Array(200);
  for (let i = 0; i < points.length; i += 2) {
    points[i] = rng() * 40 + 10;
    points[i + 1] = rng() * 20 + 10;
  }
  const index = new SpatialIndex(64, 48, 100);
  index.build(points);
  for (let q = 0; q < 1000; q++) {
    const x = rng() * 64,
      y = rng() * 48;
    let best = 0,
      dist = Infinity;
    for (let i = 0; i < 100; i++) {
      const d = (x - points[2 * i]) ** 2 + (y - points[2 * i + 1]) ** 2;
      if (d < dist) {
        dist = d;
        best = i;
      }
    }
    assert.equal(index.nearest(x, y), best);
  }
});

test('power-distance search matches brute force with nonlocal weighted winners', () => {
  const rng = random(16),
    points = poissonPoints(80, 64, 100),
    powers = new Float64Array(100);
  for (let i = 0; i < 100; i++) powers[i] = (rng() - 0.5) * 1500;
  const index = new SpatialIndex(80, 64, 100);
  index.build(points, powers);
  for (let q = 0; q < 300; q++) {
    const x = rng() * 80,
      y = rng() * 64;
    let best = -1,
      distance = Infinity;
    for (let i = 0; i < 100; i++) {
      const d = (x - points[i * 2]) ** 2 + (y - points[i * 2 + 1]) ** 2 - powers[i];
      if (d < distance) {
        distance = d;
        best = i;
      }
    }
    assert.equal(index.nearest(x, y), best);
  }
});

test('every mark has the exact same radius across brightness and frames', () => {
  const w = 64,
    h = 48,
    engine = new StippleEngine(w, h, 300),
    expected = Math.fround(engine.fixedRadius / w);
  for (const level of [0.1, 0.4, 0.7]) {
    const gray = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) gray[y * w + x] = Math.min(1, level + (0.2 * x) / w);
    for (let f = 0; f < 5; f++) {
      const out = engine.process(gray);
      assert.ok(out.length > 0);
      for (let i = 0; i < out.length; i += 3) {
        assert.equal(out[i + 2], expected);
        assert.ok(Number.isFinite(out[i]) && out[i] >= 0 && out[i] <= 1);
        assert.ok(Number.isFinite(out[i + 1]) && out[i + 1] >= 0 && out[i + 1] <= 1);
      }
    }
  }
});

test('absolute tone changes the point count, white has no marks, and dark pixels get more points', () => {
  const w = 128,
    h = 96,
    engine = new StippleEngine(w, h, 1000),
    gray = new Float32Array(w * h);
  assert.equal(engine.process(gray.fill(1)).length, 0);
  const light = engine.process(gray.fill(0.8));
  for (let f = 0; f < 30; f++) engine.process(gray.fill(0.2));
  const dark = engine.process(gray);
  assert.ok(Math.abs(dark.length / light.length - 4) < 0.05);
  assert.equal(engine.process(gray.fill(1)).length, 0);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) gray[y * w + x] = x < w / 2 ? 0.2 : 0.8;
  const out = engine.process(gray);
  let left = 0;
  for (let i = 0; i < out.length; i += 3) if (out[i] < 0.5) left++;
  assert.ok(left / (out.length / 3) > 0.72 && left / (out.length / 3) < 0.88);
});

test('dual weight updates reduce mass imbalance while all positions are held fixed', () => {
  const w = 64,
    h = 48,
    engine = new StippleEngine(w, h, 240),
    gray = new Float32Array(w * h).fill(0.4);
  engine.process(gray);
  const before = engine.measure().capacityRms,
    positions = engine.points.slice();
  for (let f = 0; f < 60; f++) {
    engine.accumulate();
    engine.updateWeights(engine.bm);
  }
  assert.deepEqual(engine.points, positions);
  assert.ok(engine.measure().capacityRms < before * 0.55);
});

test('the CPU solver lowers cost and equal-mass error on a density ramp', () => {
  const w = 128,
    h = 96,
    engine = new StippleEngine(w, h, 1000),
    gray = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) gray[y * w + x] = 0.1 + (0.8 * x) / w;
  engine.process(gray);
  const before = engine.measure();
  const ids = engine.ids.slice(0, engine.activeCount);
  for (let f = 0; f < 89; f++) engine.process(gray);
  const after = engine.measure();
  assert.ok(after.transportCost < before.transportCost * 0.8);
  assert.ok(after.capacityRms < 0.12 && after.capacityRms < before.capacityRms * 0.4);
  assert.deepEqual(
    engine.ids.slice(0, engine.activeCount),
    ids,
    'Static input should retain point identities'
  );
});

test('turning off capacity balancing gives measurably worse equal-mass error', () => {
  const w = 96,
    h = 64,
    gray = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) gray[y * w + x] = 0.1 + 0.8 * (x / w) ** 2;
  const balanced = new StippleEngine(w, h, 500),
    unbalanced = new StippleEngine(w, h, 500);
  for (let f = 0; f < 80; f++) {
    balanced.process(gray);
    unbalanced.process(gray, { balance: false });
  }
  assert.ok(balanced.measure().capacityRms < unbalanced.measure().capacityRms * 0.75);
});

test('a population deadband preserves identities under small exposure changes but follows real tone changes', () => {
  const e = new StippleEngine(64, 48, 1000, 42),
    gray = new Float32Array(64 * 48).fill(0.5);
  e.prepare(gray, { populationDeadband: 10 });
  const ids = e.ids.slice(0, e.activeCount),
    n = e.activeCount;
  for (const level of [0.503, 0.498, 0.504, 0.5]) {
    e.prepare(gray.fill(level), { populationDeadband: 10 });
    assert.equal(e.activeCount, n);
    assert.deepEqual(e.ids.slice(0, n), ids);
  }
  e.prepare(gray.fill(0.6), { populationDeadband: 10 });
  assert.ok(e.activeCount < n);
  assert.equal(e.prepare(gray.fill(1), { populationDeadband: 10 }), false);
  assert.equal(e.activeCount, 0);
});

test('switching compatible solvers preserves the same dots and transport state', () => {
  const a = new StippleEngine(32, 24, 200, 5),
    b = new StippleEngine(32, 24, 200, 7),
    gray = new Float32Array(32 * 24).fill(0.3);
  a.process(gray);
  assert.equal(b.inherit(a), true);
  for (const key of ['points', 'powers', 'ids', 'mass']) assert.deepEqual(b[key], a[key]);
  b.prepare(gray);
  assert.equal(b.activeCount, a.activeCount);
  assert.deepEqual(b.points, a.points);
  assert.equal(new StippleEngine(64, 48, 200).inherit(a), false);
});

test('versioned density preparation matches fresh preparation through ink, source, empty and population changes', () => {
  const cached = new StippleEngine(32, 24, 200, 7),
    fresh = new StippleEngine(32, 24, 200, 7);
  for (const [version, level, ink] of [
    [1, 0.3, 1],
    [1, 0.3, 1],
    [1, 0.3, 0.4],
    [1, 0.3, 0.4],
    [2, 0.8, 0.4],
    [3, 1, 1],
    [3, 1, 1],
    [4, 0.2, 1],
    [undefined, 0.5, 1],
    [4, 0.2, 1],
  ]) {
    const gray = new Float32Array(32 * 24).fill(level);
    const result = cached.prepare(gray, { inputVersion: version, ink }),
      control = fresh.prepare(gray, { ink });
    assert.equal(result, control);
    for (const key of [
      'density',
      'cdf',
      'previous',
      'points',
      'powers',
      'ids',
      'activeCount',
      'totalMass',
      'densityChange',
    ])
      assert.deepEqual(cached[key], fresh[key], key);
  }
});

test('incremental relocation matches rebuilt weighted and unweighted indices', () => {
  const rng = random(93),
    n = 100,
    points = poissonPoints(64, 48, n),
    weights = Float64Array.from({ length: n }, () => rng() * 300 - 150);
  for (const powers of [null, weights]) {
    const index = new SpatialIndex(64, 48, n),
      reference = new SpatialIndex(64, 48, n);
    index.build(points, powers);
    for (let move = 0; move < 250; move++) {
      const i = Math.floor(rng() * n);
      index.remove(i);
      const x = rng() * 64,
        y = rng() * 48;
      let best = -1,
        cost = Infinity;
      for (let j = 0; j < n; j++)
        if (j !== i) {
          const d = (x - points[2 * j]) ** 2 + (y - points[2 * j + 1]) ** 2 - (powers?.[j] || 0);
          if (d < cost) {
            best = j;
            cost = d;
          }
        }
      assert.equal(index.nearest(x, y), best, 'Removed point still participates');
      points[2 * i] = x;
      points[2 * i + 1] = y;
      if (powers) powers[i] = rng() * 400 - 200;
      index.insert(i);
      reference.build(points, powers);
      for (let q = 0; q < 10; q++) {
        const qx = rng() * 64,
          qy = rng() * 48;
        assert.equal(index.nearest(qx, qy), reference.nearest(qx, qy));
      }
    }
  }
});

test('thresholded nearest search rejects only scores that cannot win, including ties and signed powers', () => {
  const rng = random(318),
    points = Float32Array.from({ length: 600 }, (_, i) => rng() * (i % 2 ? 48 : 64));
  const powers = Float32Array.from({ length: 300 }, () => (rng() - 0.5) * 100),
    index = new SpatialIndex(64, 48, 300);
  for (const weights of [null, powers]) {
    index.build(points, weights);
    for (let q = 0; q < 500; q++) {
      const x = rng() * 64,
        y = rng() * 48,
        rho = 0.01 + rng(),
        mass = 0.1 + rng() * 4;
      const best = index.nearest(x, y),
        d =
          (x - points[2 * best]) ** 2 + (y - points[2 * best + 1]) ** 2 - (weights?.[best] ?? 0);
      const score = (d * rho) / mass;
      for (const threshold of [score, score - 1e-12, score + 1e-12, 0.4, 2]) {
        assert.equal(index.nearest(x, y, threshold, rho, mass), score <= threshold ? -1 : best);
      }
    }
  }
});
