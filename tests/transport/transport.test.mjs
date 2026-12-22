import test from 'node:test';
import assert from 'node:assert/strict';
import {
  polygonMoments,
  integrateTransport,
  TransportSolver,
} from '../reference/transport-reference.js';
import { random } from '../../src/geometry/engine.js';
const near = (a, b, tol = 1e-7) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b}`);
test('analytic rectangle moments and split-cell transport cost', () => {
  const m = polygonMoments([
    { x: 0, y: 0 },
    { x: 2, y: 0 },
    { x: 2, y: 3 },
    { x: 0, y: 3 },
  ]);
  near(m.area, 6);
  near(m.x, 6);
  near(m.y, 9);
  near(m.xx, 8);
  near(m.yy, 18);
  const s = integrateTransport([0.5, 0.5, 1.5, 0.5], [0, 0], new Float64Array([1, 1]), 2, 1);
  near(s.mass[0], 1);
  near(s.mass[1], 1);
  near(s.cost, 1 / 3);
  near(s.edges[0][2], 0.5);
});
test('certified tree cells match exhaustive clipping with signed nonlocal weights', () => {
  const rng = random(73),
    points = Float64Array.from({ length: 80 }, () => rng() * 8),
    weights = Float64Array.from({ length: 40 }, () => 20 * (rng() - 0.5)),
    density = Float64Array.from({ length: 64 }, () => 0.1 + rng());
  const a = integrateTransport(points, weights, density, 8, 8),
    b = integrateTransport(points, weights, density, 8, 8, { exhaustive: true });
  for (let i = 0; i < 40; i++) {
    near(a.mass[i], b.mass[i]);
    near(a.sx[i], b.sx[i]);
    near(a.costs[i], b.costs[i]);
  }
  near(
    a.mass.reduce((s, v) => s + v, 0),
    a.totalMass
  );
  let x = 0,
    y = 0;
  for (let k = 0; k < 64; k++) {
    x += density[k] * ((k % 8) + 0.5);
    y += density[k] * (Math.floor(k / 8) + 0.5);
  }
  near(
    a.sx.reduce((s, v) => s + v, 0),
    x
  );
  near(
    a.sy.reduce((s, v) => s + v, 0),
    y
  );
});
test('integrated dual gradient and edge Hessian agree with finite differences', () => {
  const p = [1.1, 1.3, 4.2, 1.1, 2.3, 3.7, 5.1, 4.2],
    w = [0.2, -0.1, 0.3, -0.4],
    rho = Float64Array.from({ length: 36 }, (_, i) => 0.2 + (i % 6) / 8);
  const s = integrateTransport(p, w, rho, 6, 6),
    eps = 1e-5;
  for (let j = 0; j < 4; j++) {
    const a = w.slice(),
      b = w.slice();
    a[j] += eps;
    b[j] -= eps;
    const plus = integrateTransport(p, a, rho, 6, 6),
      minus = integrateTransport(p, b, rho, 6, 6);
    near((plus.dual - minus.dual) / (2 * eps), s.target - s.mass[j], 1e-6);
    for (let i = 0; i < 4; i++) {
      let expected = 0;
      for (const [u, v, c] of s.edges) {
        if (i === j && (u === i || v === i)) expected += c;
        else if ((i === u && j === v) || (i === v && j === u)) expected -= c;
      }
      near((plus.mass[i] - minus.mass[i]) / (2 * eps), expected, 1e-6);
    }
  }
});
test('Newton projection conserves mass, balances capacities, and increases the dual', () => {
  const rng = random(6),
    p = Float64Array.from({ length: 48 }, () => 0.1 + 7.8 * rng()),
    rho = Float64Array.from({ length: 64 }, (_, i) => 0.05 + (i % 8) / 8);
  const solver = new TransportSolver(8, 8, p, rho),
    result = solver.project({ tolerance: 1e-7 });
  assert.ok(result.converged, `Residual ${result.maxError}`);
  near(
    result.mass.reduce((s, v) => s + v, 0),
    result.totalMass
  );
  for (let i = 1; i < solver.history.length; i++)
    assert.ok(solver.history[i].dual >= solver.history[i - 1].dual - 1e-9);
});
test('capacity-constrained position updates decrease true transport cost', () => {
  const p = [0.2, 0.3, 3.7, 0.2, 0.4, 3.6, 3.8, 3.8],
    rho = Float64Array.from({ length: 16 }, (_, i) => 0.1 + (i % 4) / 4),
    s = new TransportSolver(4, 4, p, rho);
  let last = s.project().cost;
  for (let i = 0; i < 6; i++) {
    const q = s.step();
    assert.ok(q.converged);
    assert.ok(q.cost <= last + 1e-8);
    last = q.cost;
  }
});
