// Continuous semi-discrete quadratic OT for piecewise-constant image density.
// Polygon operations use Float64 JS arithmetic. "Exact" means analytic
// integration of this density model, subject to floating-point roundoff.
export function clipPolygon(poly, a, b, c, tag = -1) {
  const out = [];
  for (let k = 0; k < poly.length; k++) {
    const p = poly[k],
      q = poly[(k + 1) % poly.length],
      u = a * p.x + b * p.y - c,
      v = a * q.x + b * q.y - c;
    const inside = u <= 0,
      next = v <= 0;
    if (inside !== next) {
      const t = u / (u - v);
      out.push({ x: p.x + t * (q.x - p.x), y: p.y + t * (q.y - p.y), tag: inside ? q.tag : tag });
    }
    if (next) out.push({ ...q });
  }
  return out;
}
export function polygonMoments(poly) {
  let area = 0,
    x = 0,
    y = 0,
    xx = 0,
    yy = 0;
  for (let k = 0; k < poly.length; k++) {
    const a = poly[k],
      b = poly[(k + 1) % poly.length],
      cross = a.x * b.y - b.x * a.y;
    area += cross;
    x += (a.x + b.x) * cross;
    y += (a.y + b.y) * cross;
    xx += (a.x * a.x + a.x * b.x + b.x * b.x) * cross;
    yy += (a.y * a.y + a.y * b.y + b.y * b.y) * cross;
  }
  return { area: area / 2, x: x / 6, y: y / 6, xx: xx / 12, yy: yy / 12 };
}
export function pixelIntersection(poly, x, y) {
  let p = clipPolygon(poly, -1, 0, -x);
  p = clipPolygon(p, 1, 0, x + 1);
  p = clipPolygon(p, 0, -1, -y);
  return clipPolygon(p, 0, 1, y + 1);
}

// A bounding-volume hierarchy certifies exclusions over ALL polygon vertices.
// No fixed k-nearest list: a distant, heavily weighted site must still be found.
export class PowerTree {
  constructor(points, weights) {
    this.points = points;
    this.weights = weights;
    const build = (ids) => {
      let x0 = Infinity,
        y0 = Infinity,
        x1 = -Infinity,
        y1 = -Infinity,
        w = -Infinity;
      for (const i of ids) {
        x0 = Math.min(x0, points[2 * i]);
        x1 = Math.max(x1, points[2 * i]);
        y0 = Math.min(y0, points[2 * i + 1]);
        y1 = Math.max(y1, points[2 * i + 1]);
        w = Math.max(w, weights[i]);
      }
      const node = { x0, y0, x1, y1, w };
      if (ids.length <= 8) node.ids = ids;
      else {
        const axis = x1 - x0 > y1 - y0 ? 0 : 1;
        ids.sort((a, b) => points[2 * a + axis] - points[2 * b + axis]);
        const mid = ids.length >> 1;
        node.left = build(ids.slice(0, mid));
        node.right = build(ids.slice(mid));
      }
      return node;
    };
    this.root = build(Array.from(weights, (_, i) => i));
  }
  cell(i, width, height, exhaustive = false) {
    const { points: p, weights: w } = this,
      x = p[2 * i],
      y = p[2 * i + 1];
    let poly = [
      { x: 0, y: 0, tag: -1 },
      { x: width, y: 0, tag: -1 },
      { x: width, y: height, tag: -1 },
      { x: 0, y: height, tag: -1 },
    ];
    const cut = (j) => {
      if (j === i || !poly.length) return;
      const dx = p[2 * j] - x,
        dy = p[2 * j + 1] - y;
      if (dx === 0 && dy === 0) {
        if (w[j] > w[i] || (w[j] === w[i] && j < i)) poly = [];
        return;
      }
      // Shift the bisector expression around i to reduce cancellation.
      poly = clipPolygon(
        poly,
        2 * dx,
        2 * dy,
        dx * dx + dy * dy + w[i] - w[j] + 2 * dx * x + 2 * dy * y,
        j
      );
    };
    const visit = (node) => {
      if (!poly.length) return;
      let excluded = true;
      for (const v of poly) {
        const dx = Math.max(node.x0 - v.x, 0, v.x - node.x1),
          dy = Math.max(node.y0 - v.y, 0, v.y - node.y1);
        if (dx * dx + dy * dy - node.w < (v.x - x) ** 2 + (v.y - y) ** 2 - w[i] + 1e-10) {
          excluded = false;
          break;
        }
      }
      if (excluded) return;
      if (node.ids) {
        for (const j of node.ids) cut(j);
        return;
      }
      const distance = (n) =>
        Math.max(n.x0 - x, 0, x - n.x1) ** 2 + Math.max(n.y0 - y, 0, y - n.y1) ** 2;
      if (distance(node.left) < distance(node.right)) {
        visit(node.left);
        visit(node.right);
      } else {
        visit(node.right);
        visit(node.left);
      }
    };
    if (exhaustive) for (let j = 0; j < w.length; j++) cut(j);
    else visit(this.root);
    return poly;
  }
}

export function edgeDensityIntegral(a, b, density, width, height) {
  const dx = b.x - a.x,
    dy = b.y - a.y,
    length = Math.hypot(dx, dy);
  if (length < 1e-12) return 0;
  const cuts = [0, 1];
  if (Math.abs(dx) > 1e-12)
    for (let x = Math.floor(Math.min(a.x, b.x)) + 1; x < Math.max(a.x, b.x); x++)
      cuts.push((x - a.x) / dx);
  if (Math.abs(dy) > 1e-12)
    for (let y = Math.floor(Math.min(a.y, b.y)) + 1; y < Math.max(a.y, b.y); y++)
      cuts.push((y - a.y) / dy);
  cuts.sort((u, v) => u - v);
  let total = 0;
  const sample = (x, y) =>
    density[
      Math.min(height - 1, Math.max(0, Math.floor(y))) * width +
        Math.min(width - 1, Math.max(0, Math.floor(x)))
    ];
  for (let k = 1; k < cuts.length; k++) {
    const t = (cuts[k - 1] + cuts[k]) / 2,
      x = a.x + t * dx,
      y = a.y + t * dy;
    const ex = Math.abs(dx) < 1e-12 && Math.abs(x - Math.round(x)) < 1e-9 ? 1e-7 : 0;
    const ey = Math.abs(dy) < 1e-12 && Math.abs(y - Math.round(y)) < 1e-9 ? 1e-7 : 0;
    total += (cuts[k] - cuts[k - 1]) * 0.5 * (sample(x - ex, y - ey) + sample(x + ex, y + ey));
  }
  return length * total;
}

export function integrateTransport(
  points,
  weights,
  density,
  width,
  height,
  { exhaustive = false, cells = false } = {}
) {
  const n = weights.length,
    tree = new PowerTree(points, weights),
    mass = new Float64Array(n),
    sx = new Float64Array(n),
    sy = new Float64Array(n),
    costs = new Float64Array(n),
    edges = [],
    polygons = [];
  let totalMass = 0;
  for (const rho of density) totalMass += rho;
  const target = totalMass / n;
  let cost = 0,
    dual = 0,
    rms = 0,
    maxError = 0,
    minMass = Infinity;
  for (let i = 0; i < n; i++) {
    const poly = tree.cell(i, width, height, exhaustive),
      px = points[2 * i],
      py = points[2 * i + 1];
    if (cells) polygons.push(poly);
    if (poly.length >= 3) {
      let x0 = width,
        y0 = height,
        x1 = 0,
        y1 = 0;
      for (const v of poly) {
        x0 = Math.min(x0, v.x);
        x1 = Math.max(x1, v.x);
        y0 = Math.min(y0, v.y);
        y1 = Math.max(y1, v.y);
      }
      for (let y = Math.max(0, Math.floor(y0)); y < Math.min(height, Math.ceil(y1)); y++)
        for (let x = Math.max(0, Math.floor(x0)); x < Math.min(width, Math.ceil(x1)); x++) {
          const rho = density[y * width + x];
          if (!rho) continue;
          const pixel = pixelIntersection(poly, x, y);
          if (pixel.length < 3) continue;
          // Local pixel coordinates keep tiny high-resolution cells accurate.
          const m = polygonMoments(pixel.map((v) => ({ x: v.x - x, y: v.y - y }))),
            dx = x - px,
            dy = y - py;
          mass[i] += rho * m.area;
          sx[i] += rho * (m.x + x * m.area);
          sy[i] += rho * (m.y + y * m.area);
          costs[i] +=
            rho * (m.xx + m.yy + 2 * dx * m.x + 2 * dy * m.y + (dx * dx + dy * dy) * m.area);
        }
      for (let k = 0; k < poly.length; k++) {
        const b = poly[k],
          a = poly[(k + poly.length - 1) % poly.length],
          j = b.tag;
        if (j <= i) continue;
        const distance = Math.hypot(px - points[2 * j], py - points[2 * j + 1]);
        const c = edgeDensityIntegral(a, b, density, width, height) / (2 * distance);
        if (c > 1e-14) edges.push([i, j, c]);
      }
    }
    cost += costs[i];
    dual += costs[i] + weights[i] * (target - mass[i]);
    const error = target ? mass[i] / target - 1 : 0;
    rms += error * error;
    maxError = Math.max(maxError, Math.abs(error));
    minMass = Math.min(minMass, mass[i]);
  }
  return {
    mass,
    sx,
    sy,
    costs,
    edges,
    cells: polygons,
    target,
    totalMass,
    cost,
    dual,
    capacityRms: Math.sqrt(rms / n),
    maxError,
    minMass,
  };
}

const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
function zeroMean(v) {
  const mean = v.reduce((s, x) => s + x, 0) / v.length;
  for (let i = 0; i < v.length; i++) v[i] -= mean;
  return v;
}
export function solveLaplacian(
  edges,
  rhs,
  { tolerance = 1e-7, maxIterations = 500, ridge = 1e-10 } = {}
) {
  const n = rhs.length,
    diagonal = new Float64Array(n);
  for (const [i, j, c] of edges) {
    diagonal[i] += c;
    diagonal[j] += c;
  }
  const regularizer = Math.max(1e-14, (diagonal.reduce((s, x) => s + x, 0) / n) * ridge);
  const x = new Float64Array(n),
    r = zeroMean(Float64Array.from(rhs)),
    z = new Float64Array(n),
    p = new Float64Array(n),
    ap = new Float64Array(n);
  const precondition = () => {
    for (let i = 0; i < n; i++) z[i] = r[i] / Math.max(diagonal[i] + regularizer, 1e-14);
    zeroMean(z);
  };
  precondition();
  p.set(z);
  let rz = dot(r, z),
    initial = Math.sqrt(dot(r, r)),
    iterations = 0;
  for (
    ;
    iterations < maxIterations && Math.sqrt(dot(r, r)) > tolerance * Math.max(initial, 1e-30);
    iterations++
  ) {
    for (let i = 0; i < n; i++) ap[i] = regularizer * p[i];
    for (const [i, j, c] of edges) {
      const d = c * (p[i] - p[j]);
      ap[i] += d;
      ap[j] -= d;
    }
    const denom = dot(p, ap);
    if (!(denom > 0)) break;
    const alpha = rz / denom;
    for (let i = 0; i < n; i++) {
      x[i] += alpha * p[i];
      r[i] -= alpha * ap[i];
    }
    zeroMean(r);
    precondition();
    const next = dot(r, z),
      beta = next / Math.max(rz, 1e-300);
    rz = next;
    for (let i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
  }
  return {
    direction: zeroMean(x),
    iterations,
    relativeResidual: Math.sqrt(dot(r, r)) / Math.max(initial, 1e-30),
  };
}

export class TransportSolver {
  constructor(width, height, points, density) {
    this.width = width;
    this.height = height;
    this.points = Float64Array.from(points);
    this.weights = new Float64Array(points.length / 2);
    this.density = Float64Array.from(density);
    this.history = [];
  }
  measure(options) {
    return integrateTransport(
      this.points,
      this.weights,
      this.density,
      this.width,
      this.height,
      options
    );
  }
  project({ tolerance = 1e-5, maxIterations = 40 } = {}) {
    let state = this.measure(),
      iterations = 0,
      backtracks = 0;
    const floor = Math.min(state.minMass * 0.5, state.target * 0.25);
    for (; iterations < maxIterations && state.maxError > tolerance; iterations++) {
      const residual = Float64Array.from(state.mass, (m) => state.target - m),
        old = this.weights.slice();
      let { direction, relativeResidual } = solveLaplacian(state.edges, residual);
      let slope = dot(direction, residual);
      if (!(slope > 0) || relativeResidual > 0.1) {
        direction = Float64Array.from(
          residual,
          (r) => (r * this.width * this.height) / Math.max(state.totalMass, 1e-20)
        );
        slope = dot(direction, residual);
      }
      let accepted = false,
        step = 1;
      for (let trial = 0; trial < 40; trial++, step *= 0.5, backtracks++) {
        for (let i = 0; i < old.length; i++) this.weights[i] = old[i] + step * direction[i];
        zeroMean(this.weights);
        const candidate = this.measure();
        if (
          candidate.minMass >= floor &&
          candidate.dual >=
            state.dual + 1e-4 * step * slope - 1e-12 * Math.max(1, Math.abs(state.dual))
        ) {
          state = candidate;
          accepted = true;
          this.history.push({
            kind: 'weights',
            dual: state.dual,
            maxError: state.maxError,
            step,
          });
          break;
        }
      }
      if (!accepted) {
        this.weights.set(old);
        break;
      }
    }
    return { ...state, iterations, backtracks, converged: state.maxError <= tolerance };
  }
  step({ tolerance = 1e-5, rate = 1 } = {}) {
    const before = this.project({ tolerance });
    if (!before.converged) return { ...before, moved: false };
    const oldPoints = this.points.slice(),
      oldWeights = this.weights.slice();
    let alpha = rate;
    for (let trial = 0; trial < 16; trial++, alpha *= 0.5) {
      let predicted = 0;
      for (let i = 0; i < this.weights.length; i++) {
        const dx = before.sx[i] / before.mass[i] - oldPoints[2 * i],
          dy = before.sy[i] / before.mass[i] - oldPoints[2 * i + 1];
        this.points[2 * i] = oldPoints[2 * i] + alpha * dx;
        this.points[2 * i + 1] = oldPoints[2 * i + 1] + alpha * dy;
        predicted += 2 * before.mass[i] * (dx * dx + dy * dy);
      }
      this.weights.set(oldWeights);
      const after = this.project({ tolerance });
      if (
        after.converged &&
        after.cost <= before.cost - 1e-4 * alpha * predicted + 1e-10 * Math.max(1, before.cost)
      ) {
        this.history.push({ kind: 'positions', cost: after.cost, step: alpha });
        return { ...after, moved: true, positionStep: alpha };
      }
    }
    this.points.set(oldPoints);
    this.weights.set(oldWeights);
    return { ...before, moved: false };
  }
}
