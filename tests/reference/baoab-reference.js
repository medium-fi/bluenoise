import { integrateTransport } from './transport-reference.js';
import { softNewtonDirection } from './soft-laplacian-reference.js';

// Independent Float64 reference: maximize the ridge-regularized power dual.
// Its upper/lower energy interval is exact for the measured partition (up to
// floating point), even when the weight solve is unfinished.
export function softReference(
  points,
  density,
  width,
  height,
  {
    weights = new Float64Array(points.length / 2),
    kappa = (4 * width * height) / (points.length / 2),
    tolerance = 1e-8,
    maxIterations = 100,
  } = {}
) {
  const n = points.length / 2,
    m = density.reduce((s, x) => s + x, 0) / n,
    ridge = m / kappa,
    scale = n / (m * width * height);
  weights = Float64Array.from(weights);
  const measure = () => {
    const s = integrateTransport(points, weights, density, width, height),
      residual = Float64Array.from(s.mass, (mass, i) => m - mass - ridge * weights[i]);
    let dual = s.dual,
      upper = s.cost;
    for (let i = 0; i < n; i++) {
      dual -= (ridge * weights[i] ** 2) / 2;
      upper += (s.mass[i] - m) ** 2 / (2 * ridge);
    }
    return {
      ...s,
      residual,
      energy: dual * scale,
      upper: upper * scale,
      maxResidual: Math.max(...residual.map((x) => Math.abs(x / m))),
    };
  };
  let s = measure(),
    iteration = 0;
  for (; iteration < maxIterations && s.maxResidual > tolerance; iteration++) {
    const x = softNewtonDirection(s.edges, s.residual, ridge, {
      maxIterations: Math.max(32, 2 * n),
      tolerance: 1e-10,
    });
    const old = weights.slice(),
      slope = s.residual.reduce((v, a, i) => v + a * x[i], 0) * scale;
    let accepted = false;
    for (let a = 1; a > 1e-9; a *= 0.5) {
      for (let i = 0; i < n; i++) weights[i] = old[i] + a * x[i];
      const candidate = measure();
      if (candidate.energy >= s.energy + 1e-4 * a * slope - 1e-13) {
        s = candidate;
        accepted = true;
        break;
      }
    }
    if (!accepted) {
      weights.set(old);
      break;
    }
  }
  const gradient = new Float64Array(2 * n);
  for (let i = 0; i < n; i++) {
    gradient[2 * i] = 2 * (s.mass[i] * points[2 * i] - s.sx[i]) * scale * width;
    gradient[2 * i + 1] = 2 * (s.mass[i] * points[2 * i + 1] - s.sy[i]) * scale * height;
  }
  return {
    ...s,
    weights,
    gradient,
    iterations: iteration,
    converged: s.maxResidual <= tolerance,
  };
}
