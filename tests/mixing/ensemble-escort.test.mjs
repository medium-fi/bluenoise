import test from 'node:test';
import assert from 'node:assert/strict';
import { PilotGrid, ConfigurationEscort, binSampler } from '../../src/mixing/ensemble-escort.js';
import { populationPlan } from '../../src/mixing/ensemble-population.js';
import { EscortedBAOAB } from '../../src/mixing/escorted-baoab.js';
import { StippleEngine, random } from '../../src/geometry/engine.js';

function image(w, h, fn) {
  const density = Float32Array.from({ length: w * h }, (_, i) => fn(i % w, Math.floor(i / w)));
  let totalMass = 0;
  const cdf = Float64Array.from(density, (m) => (totalMass += m));
  return { width: w, height: h, density, cdf, totalMass, rng: random(17) };
}
function near(a, b, tol = 1e-8) {
  assert.ok(Math.abs(a - b) <= tol, `${a} vs ${b}`);
}

test('fractional microcell masses equal independent pixel overlaps, including edge bins', () => {
  const w = 113,
    h = 79,
    e = image(w, h, (x, y) => (x % 7 === 0 || y % 13 === 0 ? 1 : 0)),
    g = new PilotGrid(w, h, 12000);
  const source = g.read(e, 0.003);
  near(
    source.micro.reduce((a, b) => a + b),
    e.totalMass
  );
  for (const [i, mass] of source.bins.entries()) {
    const bx = i % g.binCols,
      by = Math.floor(i / g.binCols),
      x0 = (bx * w) / g.binCols,
      x1 = ((bx + 1) * w) / g.binCols,
      y0 = (by * h) / g.binRows,
      y1 = ((by + 1) * h) / g.binRows;
    let sum = 0;
    for (let y = Math.floor(y0); y < Math.ceil(y1); y++)
      for (let x = Math.floor(x0); x < Math.ceil(x1); x++) {
        sum +=
          e.density[y * w + x] *
          (Math.min(x1, x + 1) - Math.max(x0, x)) *
          (Math.min(y1, y + 1) - Math.max(y0, y));
      }
    near(sum, mass);
    if (!sum) continue;
    const sample = binSampler(e, g, i),
      p = new Float64Array(2);
    for (let k = 0; k < 16; k++) {
      sample(p);
      assert.equal(g.bin(...p), i);
      assert.equal(e.density[Math.floor(p[1]) * w + Math.floor(p[0])], 1);
    }
  }
});

test('actual configuration map fixes patch boundaries and its log determinant matches finite differences', () => {
  const w = 96,
    h = 64,
    g = new PilotGrid(w, h, 1200),
    rng = random(125);
  const before = image(
    w,
    h,
    (x, y) => 0.05 + (x % 32 < 13 ? 0.8 : 0.1) + (y % 32 < 7 ? 0.03 : 0)
  );
  const after = image(w, h, (x, y) => 0.05 + (y % 32 < 18 ? 0.8 : 0.1) + (x % 32 < 8 ? 0.05 : 0));
  const a = g.read(before, 0.003),
    b = g.read(after, 0.003),
    map = new ConfigurationEscort(g).prepare(a, b, 16, 16);
  const p = new Float64Array(3),
    xp = new Float64Array(2),
    xm = xp.slice(),
    yp = xp.slice(),
    ym = xp.slice(),
    h0 = 1e-5;
  let moved = 0;
  for (let i = 0; i < 1200; i++) {
    const x = w * (0.0001 + 0.9998 * rng()),
      y = h * (0.0001 + 0.9998 * rng());
    map.point(x, y, p, true);
    map.point(x + h0, y, xp);
    map.point(x - h0, y, xm);
    map.point(x, y + h0, yp);
    map.point(x, y - h0, ym);
    const det =
      ((xp[0] - xm[0]) * (yp[1] - ym[1]) - (yp[0] - ym[0]) * (xp[1] - xm[1])) / (4 * h0 * h0);
    assert.ok(det > 0);
    near(Math.log(det), p[2], 3e-5);
    assert.equal(Math.min(g.cols - 1, Math.floor(p[0] / g.w)), Math.floor(x / g.w));
    assert.equal(Math.min(g.rows - 1, Math.floor(p[1] / g.h)), Math.floor(y / g.h));
    if (Math.hypot(p[0] - x, p[1] - y) > 0.01) moved++;
  }
  assert.ok(moved > 600);
  for (let x = 0; x <= g.cols; x++)
    for (let k = 0; k < 10; k++) {
      const y = h * rng();
      map.point(x * g.w, y, p);
      near(p[0], x * g.w);
      near(p[1], y);
    }
  for (let y = 0; y <= g.rows; y++)
    for (let k = 0; k < 10; k++) {
      const x = w * rng();
      map.point(x, y * g.h, p);
      near(p[0], x);
      near(p[1], y * g.h);
    }
});

test('positive exposure rescaling leaves the fixed-count configuration exactly still', () => {
  const g = new PilotGrid(48, 32, 500),
    e = image(48, 32, (x, y) => (1 + ((x + y) % 7)) / 8),
    f = image(48, 32, (x, y) => (1 + ((x + y) % 7)) / 16);
  const a = g.read(e, 0.003),
    b = g.read(f, 0.003),
    map = new ConfigurationEscort(g).prepare(a, b, 15, 15);
  assert.ok(map.maps.every((m) => !m.active));
  assert.deepEqual(map.point(11.21, 21.01, [0, 0, 0], true), [11.21, 21.01, 0]);
});

test('one-site truncated Gaussian transfer has constant generalized work and recovers extreme ranks', () => {
  const w = 32,
    h = 20,
    theta = 0.003,
    g = new PilotGrid(w, h, 2),
    p = new Float64Array(3),
    q = p.slice();
  const a = g.read(
      image(w, h, (x, y) => (x === 2 && y === 2 ? 1 : 0)),
      theta
    ),
    b = g.read(
      image(w, h, (x, y) => (x === 25 && y === 15 ? 1 : 0)),
      theta
    );
  const forward = new ConfigurationEscort(g).prepare(a, b, 1, 1),
    back = new ConfigurationEscort(g).prepare(b, a, 1, 1);
  const energy = (x, y, m) => ((x - m.centreX) ** 2 + (y - m.centreY) ** 2) / (w * h);
  let reference;
  for (const [x, y] of [
    [0.003, 0.004],
    [0.6, 1.2],
    [2, 2.2],
    [2.5, 2.5],
    [4, 5],
    [8, 1],
    [15, 7],
  ]) {
    forward.point(x, y, p, true);
    const work = (energy(p[0], p[1], b) - energy(x, y, a)) / theta - p[2];
    reference ??= work;
    near(work, reference, 2e-6);
    // A far tail can round to the wall and lose its representable rank.
    if (p[0] < w - 1e-9 && p[1] < h - 1e-9) {
      back.point(p[0], p[1], q, true);
      near(q[0], x, 1e-4);
      near(q[1], y, 1e-4);
    }
  }
  const same = g.read(
    image(w, h, (x, y) => (x === 2 && (y === 1 || y === 3) ? 0.5 : 0)),
    theta
  );
  near(same.centreX, a.centreX);
  near(same.centreY, a.centreY);
  assert.deepEqual(
    new ConfigurationEscort(g).prepare(a, same, 1, 1).point(4, 8, [0, 0, 0], true),
    [4, 8, 0]
  );
});

test('integer apportionment conserves count, suppresses undriven turnover and never inserts in empty support', () => {
  const rng = random(28);
  for (let k = 0; k < 900; k++) {
    const n = 25,
      actual = Int32Array.from({ length: n }, () => Math.floor(8 * rng()));
    const prev = Float64Array.from(actual, (x) => x * rng()),
      next = Float64Array.from(actual, () => (rng() < 0.4 ? 0 : 10 * rng()));
    const oldN = actual.reduce((a, b) => a + b),
      newN = 1 + Math.floor(190 * rng()),
      v = new Float64Array(n);
    const counts = populationPlan(
      actual,
      prev,
      next,
      oldN,
      newN,
      prev.reduce((a, b) => a + b),
      next.reduce((a, b) => a + b),
      v
    );
    assert.equal(
      counts.reduce((a, b) => a + b),
      newN
    );
    for (let i = 0; i < n; i++) {
      assert.ok(counts[i] >= 0);
      if (!next[i]) assert.ok(counts[i] <= actual[i]);
    }
    assert.deepEqual(
      populationPlan(
        actual,
        next,
        next,
        oldN,
        oldN,
        next.reduce((a, b) => a + b),
        next.reduce((a, b) => a + b),
        v
      ),
      actual
    );
  }
});

test('a large-budget worker can split and merge a faint global pair, compact IDs and restart after empty input', () => {
  const w = 48,
    h = 32,
    e = new StippleEngine(w, h, 1024, 7),
    s = new EscortedBAOAB(e, {}, {}),
    options = { mixing: { temperature: 0.003 } };
  const set = (n) => {
    const m = image(w, h, () => n / e.count);
    Object.assign(e, { totalMass: m.totalMass });
    e.density.set(m.density);
    e.cdf.set(m.cdf);
  };
  s.work = {};
  set(1);
  e.resetSite(e.activeCount++, w / 2, h / 2, 1);
  const original = e.ids[0];
  s.rememberSource(options);
  set(2);
  s.advanceSource(2, options);
  assert.equal(s.work.split, 1);
  assert.equal(e.activeCount, 2);
  assert.equal(e.ids[0], original);
  assert.ok(Math.hypot(e.points[0] - e.points[2], e.points[1] - e.points[3]) > w / 4);
  set(1);
  s.advanceSource(1, options);
  assert.equal(e.activeCount, 1);
  assert.equal(s.work.merged, 1);
  for (const count of [35, 19, 120, 2, 1, 1, 16]) {
    set(count);
    s.advanceSource(count, options);
    assert.equal(e.activeCount, count);
    assert.equal(new Set(e.ids.subarray(0, count)).size, count);
    for (let i = 0; i < count; i++) {
      assert.ok(e.points[2 * i] >= 0 && e.points[2 * i] <= w);
      assert.ok(e.points[2 * i + 1] >= 0 && e.points[2 * i + 1] <= h);
    }
  }
  set(0);
  e.activeCount = 0;
  s.rememberSource(options);
  assert.equal(s.local.before, null);
  assert.equal(s.small.before, null);
  set(1);
  e.resetSite(e.activeCount++, 2, 3, 1);
  s.rememberSource(options);
  assert.ok(s.small.before);
});

test('a fixed global count can split a sparse patch while another patch merges', () => {
  const w = 64,
    h = 64,
    e = new StippleEngine(w, h, 768, 23),
    s = new EscortedBAOAB(e, {}, {}),
    options = { mixing: { temperature: 0.001 } };
  const set = (counts) => {
    const m = image(w, h, (x, y) =>
      x % 32 < 16 && y % 32 < 16 ? counts[(x >> 5) + 2 * (y >> 5)] / 4 : 0
    );
    e.density.set(m.density);
    e.cdf.set(m.cdf);
    e.totalMass = m.totalMass;
  };
  set([1, 2, 3, 2]);
  for (const [t, n] of [1, 2, 3, 2].entries())
    for (let k = 0; k < n; k++)
      e.resetSite(e.activeCount++, 8 + (t % 2) * 32 + 2 * k, 8 + (t >> 1) * 32, 1);
  s.work = {};
  s.rememberSource(options);
  const oldIds = new Set(e.ids.subarray(0, 8));
  set([2, 1, 3, 2]);
  s.advanceSource(8, options);
  assert.equal(s.work.split, 1);
  assert.equal(s.work.merged, 1);
  assert.equal(e.activeCount, 8);
  assert.equal(Array.from(e.ids.subarray(0, 8)).filter((id) => !oldIds.has(id)).length, 1);
  const counts = [0, 0, 0, 0];
  for (let i = 0; i < 8; i++) counts[(e.points[2 * i] >> 5) + 2 * (e.points[2 * i + 1] >> 5)]++;
  assert.deepEqual(counts, [2, 1, 3, 2]);
});

test('a zero-radius pilot can open support without a singular radial map', () => {
  const rng = random(9),
    g = new PilotGrid(32, 32, 4);
  const a = g.read(
    image(32, 32, (x, y) => (x === 14 && y === 14 ? 1 : 0)),
    0.003
  );
  const b = g.read(
    image(32, 32, (x, y) => ((x === 6 || x === 22) && y === 14 ? 0.5 : 0)),
    0.003
  );
  const map = new ConfigurationEscort(g).prepare(a, b, 2, 2),
    p = new Float64Array(3),
    q = p.slice();
  const { cx, cy } = map.maps[0];
  map.point(cx, cy, p, true);
  for (let i = 0; i < 12; i++) {
    const x = cx + 1e-7 * rng(),
      y = cy + 1e-7 * rng();
    map.point(x, y, q, true);
    assert.ok(Math.hypot(q[0] - p[0], q[1] - p[1]) < 1e-6);
    assert.ok(Number.isFinite(q[2]));
  }
});

test('a birth proposal straddling an edge draws from the exact positive pixel gain', () => {
  const w = 53,
    h = 39,
    g = new PilotGrid(w, h, 4),
    before = image(w, h, () => 0.5),
    after = image(w, h, (x, y) => (x === 24 && y === 16 ? 0.6 : 0.5));
  const draw = binSampler(after, g, 0, before.density, 1, 1),
    p = new Float64Array(2);
  for (let k = 0; k < 256; k++) {
    draw(p);
    assert.equal(Math.floor(p[0]), 24);
    assert.equal(Math.floor(p[1]), 16);
  }
});
