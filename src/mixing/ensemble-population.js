import { binSampler } from './ensemble-escort.js';

const clip = (x, lo, hi) => Math.min(hi, Math.max(x, lo));
const reflect = (x, length) =>
  length - Math.abs(x - 2 * length * Math.floor(x / (2 * length)) - length);

// Estimate how much source mass the deterministic coordinate map already
// transported. Push a microcell's rectangle by its centre displacement and
// deposit exact overlap on the coarser count bins. No mass crosses a patch.
function pushedBins(escort, source) {
  const g = escort.grid,
    values = source.bins.slice();
  if (g.binsPerSide === 1) return values;
  const w = g.w / 8,
    h = g.h / 8,
    out = new Float64Array(2);
  for (let t = 0; t < g.size; t++) {
    if (!escort.maps[t].active) continue;
    const ox = (t % g.cols) * g.w,
      oy = Math.floor(t / g.cols) * g.h;
    const b0 = 2 * (t % g.cols) + 2 * Math.floor(t / g.cols) * g.binCols;
    for (let j = 0; j < 64; j++) {
      const m = source.micro[t * 64 + j];
      if (!m) continue;
      const ix = j % 8,
        iy = j >> 3,
        x = ox + (ix + 0.5) * w,
        y = oy + (iy + 0.5) * h;
      const bound = escort.maps[t].bound;
      if (Math.abs(ix - 3.5) * w >= bound + w / 2 && Math.abs(iy - 3.5) * h >= bound + h / 2)
        continue;
      escort.point(x, y, out);
      const right = clip((out[0] - ox - g.w / 2) / w + 0.5, 0, 1);
      const down = clip((out[1] - oy - g.h / 2) / h + 0.5, 0, 1);
      values[b0 + (ix >> 2) + (iy >> 2) * g.binCols] -= m;
      values[b0] += m * (1 - right) * (1 - down);
      values[b0 + 1] += m * right * (1 - down);
      values[b0 + g.binCols] += m * (1 - right) * down;
      values[b0 + g.binCols + 1] += m * right * down;
    }
  }
  return values;
}

// Quantize only the driven change that also improves the current local fit.
// A fractional remainder accumulates on sustained sub-mark source changes.
// Project the net change onto the prescribed global count before rounding.
export function populationPlan(actual, previous, target, oldN, newN, oldMass, newMass, carry) {
  const values = new Float64Array(actual.length),
    goals = new Float64Array(actual.length);
  let sum = 0;
  for (let i = 0; i < values.length; i++) {
    const goal = (newN * target[i]) / newMass,
      old = (oldN * Math.max(0, previous[i])) / oldMass,
      drive = goal - old;
    goals[i] = goal;
    const sign = Math.sign(drive),
      gap = sign * (goal - actual[i]);
    // The unmatched fraction of the two source masses also relaxes an
    // existing tracking error of the same sign during sustained motion.
    const replaced = Math.abs(drive) / Math.max(1, old, goal);
    const request = Math.abs(drive) + replaced * Math.max(0, gap - Math.abs(drive));
    const d =
      Math.abs(drive) > 1e-9 && gap > 0
        ? sign * Math.min(gap, request + Math.max(0, sign * carry[i]))
        : 0;
    values[i] = Math.max(0, actual[i] + d);
    sum += values[i];
  }
  const net = newN - sum;
  if (Math.abs(net) > 1e-8) {
    let room = 0;
    const sign = Math.sign(net);
    for (let i = 0; i < values.length; i++) room += Math.max(0, sign * (goals[i] - values[i]));
    for (let i = 0; i < values.length; i++)
      values[i] += (net * Math.max(0, sign * (goals[i] - values[i]))) / room;
  }
  const counts = Int32Array.from(values, (x) => Math.floor(Math.max(0, x)));
  const remainder = newN - counts.reduce((a, b) => a + b, 0);
  if (remainder) {
    const order = Array.from(counts.keys()).sort(
      (a, b) => values[b] - counts[b] - (values[a] - counts[a]) || a - b
    );
    for (let k = 0; k < remainder; k++) counts[order[k]]++;
  }
  for (let i = 0; i < counts.length; i++) carry[i] = clip(values[i] - counts[i], -1, 1);
  return counts;
}

// A one-to-two chart retains the common translation and introduces one
// relative coordinate. Its curvature is proportional to N^2 * patch mass
// fraction / image area in the global normalized BNOT potential.
function coupleSparsePatches(
  e,
  g,
  before,
  after,
  oldPoints,
  oldN,
  newN,
  actual,
  goal,
  binOf,
  removed,
  births,
  stats,
  theta,
  normal
) {
  const oldCount = new Int32Array(g.size),
    newCount = oldCount.slice();
  for (let b = 0; b < actual.length; b++) {
    const t = g.tileForBin[b];
    oldCount[t] += actual[b];
    newCount[t] += goal[b];
  }
  const groups = new Map();
  for (let t = 0; t < g.size; t++) {
    if (
      oldCount[t] + newCount[t] === 3 &&
      oldCount[t] &&
      newCount[t] &&
      before.patches[t].mass &&
      after.patches[t].mass
    )
      groups.set(t, []);
  }
  if (!groups.size) return;
  for (let i = 0; i < oldN; i++) groups.get(g.tileForBin[binOf[i]])?.push(i);
  for (const [t, ids] of groups) {
    const a = before.patches[t],
      b = after.patches[t],
      ox = (t % g.cols) * g.w,
      oy = Math.floor(t / g.cols) * g.h;
    const oldFraction = a.mass / before.total,
      newFraction = b.mass / after.total;
    const scale = (oldN / newN) * Math.sqrt(oldFraction / newFraction);
    let x = 0,
      y = 0;
    for (const i of ids) {
      x += oldPoints[2 * i] / ids.length;
      y += oldPoints[2 * i + 1] / ids.length;
    }
    const ax = g.size === 1 ? before.centreX : a.x,
      ay = g.size === 1 ? before.centreY : a.y;
    const bx = g.size === 1 ? after.centreX : b.x,
      by = g.size === 1 ? after.centreY : b.y;
    const cx = bx + scale * (x - ox - ax),
      cy = by + scale * (y - oy - ay);
    let keep = ids[0],
      dx = 0,
      dy = 0;
    if (ids.length === 1) {
      let rank = e.rng() * b.weight.reduce((x, y) => x + y, 0),
        k = 0;
      while (k + 1 < b.weight.length && rank >= b.weight[k]) rank -= b.weight[k++];
      const axis = g.axes[k],
        sign = e.rng() < 0.5 ? 1 : -1;
      const sigma = Math.sqrt((g.width * g.height * theta) / (2 * newN * newN * newFraction));
      const r = b.radii[k] * sign + sigma * normal(),
        tangent = sigma * normal();
      dx = r * axis.nx - tangent * axis.ny;
      dy = r * axis.ny + tangent * axis.nx;
      births.push(ox + reflect(cx - dx, g.w), oy + reflect(cy - dy, g.h));
      stats.split++;
    } else {
      const retire = e.rng() < 0.5 ? 0 : 1;
      removed[ids[retire]] = 1;
      keep = ids[1 - retire];
      stats.merged++;
    }
    e.points[2 * keep] = ox + reflect(cx + dx, g.w);
    e.points[2 * keep + 1] = oy + reflect(cy + dy, g.h);
  }
  // Counts in these patches have already been allocated jointly.
  for (let b = 0; b < goal.length; b++) if (groups.has(g.tileForBin[b])) goal[b] = actual[b];
}

export class LocalExchange {
  constructor(grid) {
    this.grid = grid;
    this.carry = new Float64Array(grid.binCols * grid.binRows);
    this.workspace = new Float32Array(grid.budget * 2);
  }

  apply(e, escort, oldPilot, newPilot, desired, temperature, normal, previousDensity) {
    const g = this.grid,
      oldN = e.activeCount,
      nBins = this.carry.length;
    const stats = { matched: 0, split: 0, merged: 0, escortRmsPx: 0, escortMaxPx: 0 };
    this.workspace.set(e.points.subarray(0, oldN * 2));
    const actual = new Int32Array(nBins),
      binOf = new Int32Array(oldN),
      p = new Float64Array(2);
    let squared = 0,
      max = 0;
    for (let i = 0; i < oldN; i++) {
      const x = e.points[2 * i],
        y = e.points[2 * i + 1];
      escort.point(x, y, p);
      const d2 = (p[0] - x) ** 2 + (p[1] - y) ** 2;
      squared += d2;
      max = Math.max(max, d2);
      e.points[2 * i] = p[0];
      e.points[2 * i + 1] = p[1];
      const b = g.bin(e.points[2 * i], e.points[2 * i + 1]);
      binOf[i] = b;
      actual[b]++;
    }
    stats.escortRmsPx = Math.sqrt(squared / oldN);
    stats.escortMaxPx = Math.sqrt(max);
    const goal = populationPlan(
      actual,
      pushedBins(escort, oldPilot),
      newPilot.bins,
      oldN,
      desired,
      oldPilot.total,
      newPilot.total,
      this.carry
    );
    if (!actual.some((v, i) => v !== goal[i])) return stats;
    const donors = Array(nBins).fill(null),
      removed = new Uint8Array(oldN),
      births = [];
    coupleSparsePatches(
      e,
      g,
      oldPilot,
      newPilot,
      this.workspace,
      oldN,
      desired,
      actual,
      goal,
      binOf,
      removed,
      births,
      stats,
      temperature,
      normal
    );
    for (let i = 0; i < oldN; i++)
      if (actual[binOf[i]] > goal[binOf[i]]) (donors[binOf[i]] ??= []).push(i);
    // Reverse best-candidate deletion approximates the increase in transport
    // cost of relinquishing a cell to its nearest survivor. Recompute gaps
    // after each deletion so adjacent removals do not excavate a hole.
    e.index.build(e.points, null, oldN);
    if (stats.merged) for (let i = 0; i < oldN; i++) if (removed[i]) e.index.remove(i);
    const oldScale = oldN / oldPilot.total,
      newScale = desired / newPilot.total;
    const pair = new Float64Array(4),
      mapped = new Float64Array(3);
    const loss = new Float32Array(oldN);
    for (let b = 0; b < nBins; b++)
      if (donors[b]) {
        const all = donors[b],
          selected = [];
        if (!goal[b]) {
          for (const i of all) {
            e.index.remove(i);
            removed[i] = 1;
          }
          continue;
        }
        let peak = 0;
        if (previousDensity)
          for (const i of all) {
            const x = this.workspace[2 * i],
              y = this.workspace[2 * i + 1];
            escort.point(x, y, mapped, true);
            const pixel =
              clip(Math.floor(x), 0, e.width - 1) +
              e.width * clip(Math.floor(y), 0, e.height - 1);
            const old = oldScale * previousDensity[pixel];
            loss[i] =
              old > 0
                ? Math.max(
                    0,
                    1 - (newScale * e.densityAt(mapped[0], mapped[1]) * Math.exp(mapped[2])) / old
                  )
                : 0;
            peak = Math.max(peak, loss[i]);
          }
        const declining = [],
          other = [];
        for (const i of all) (loss[i] > Math.max(1e-5, peak * 0.125) ? declining : other).push(i);
        for (let k = 0; k < actual[b] - goal[b]; k++) {
          const pool = declining.length ? declining : other;
          let chosen = 0,
            minimum = Infinity;
          for (let trial = 0; trial < Math.min(6, pool.length); trial++) {
            const at = Math.floor(e.rng() * pool.length),
              i = pool[at],
              x = e.points[2 * i],
              y = e.points[2 * i + 1];
            e.index.nearestPair(x, y, pair);
            const cost = (e.densityAt(x, y) * pair[3] * pair[3]) / Math.max(0.05, loss[i]);
            if (cost < minimum) {
              chosen = at;
              minimum = cost;
            }
          }
          const i = pool[chosen];
          pool[chosen] = pool[pool.length - 1];
          pool.pop();
          e.index.remove(i);
          removed[i] = 1;
          selected.push(i);
        }
        donors[b] = selected;
      }
    let n = 0;
    for (let i = 0; i < oldN; i++)
      if (!removed[i]) {
        this.workspace[2 * n] = e.points[2 * i];
        this.workspace[2 * n + 1] = e.points[2 * i + 1];
        n++;
      }
    this.workspace.set(births, 2 * n);
    n += births.length / 2;
    e.index.build(this.workspace, null, n);
    const bw = g.width / g.binCols,
      bh = g.height / g.binRows;
    for (let b = 0; b < nBins; b++)
      if (goal[b] > actual[b]) {
        const sample = binSampler(e, g, b, previousDensity, oldScale, newScale),
          missing = goal[b] - actual[b];
        const spacing = Math.sqrt((bw * bh) / Math.max(1, goal[b])),
          limit = Math.min(1.5 * spacing, bw, bh);
        for (let j = 0; j < missing; j++) {
          let x = 0,
            y = 0,
            score = -1;
          for (let trial = 0; trial < 4; trial++) {
            sample(p);
            const ink = e.densityAt(p[0], p[1]),
              nearest = e.index.nearest(p[0], p[1], score, ink);
            if (nearest < 0 && n) continue;
            const quality =
              nearest < 0
                ? 1
                : ink *
                  ((p[0] - this.workspace[2 * nearest]) ** 2 +
                    (p[1] - this.workspace[2 * nearest + 1]) ** 2);
            if (quality > score) {
              score = quality;
              x = p[0];
              y = p[1];
            }
          }
          this.workspace[2 * n] = x;
          this.workspace[2 * n + 1] = y;
          e.index.insert(n++);
          // Unbalanced matching: carrying an identity farther than the local
          // transport radius costs more than a removal and a fresh insertion.
          let donorBin = -1,
            slot = -1,
            best = limit * limit;
          for (
            let by = Math.max(0, Math.floor((y - limit) / bh));
            by <= Math.min(g.binRows - 1, Math.floor((y + limit) / bh));
            by++
          )
            for (
              let bx = Math.max(0, Math.floor((x - limit) / bw));
              bx <= Math.min(g.binCols - 1, Math.floor((x + limit) / bw));
              bx++
            ) {
              const ub = by * g.binCols + bx,
                list = donors[ub];
              if (!list) continue;
              for (let k = 0; k < Math.min(16, list.length); k++) {
                const i = list[k],
                  d = (e.points[2 * i] - x) ** 2 + (e.points[2 * i + 1] - y) ** 2;
                if (d < best) {
                  best = d;
                  donorBin = ub;
                  slot = k;
                }
              }
            }
          if (slot < 0) {
            births.push(x, y);
            continue;
          }
          const list = donors[donorBin],
            i = list[slot];
          list[slot] = list[list.length - 1];
          list.pop();
          removed[i] = 0;
          e.points[2 * i] = x;
          e.points[2 * i + 1] = y;
          stats.matched++;
        }
      }
    // Descending removals respect swap-with-last slot storage.
    for (let i = oldN - 1; i >= 0; i--) if (removed[i]) e.removeSite(i);
    for (let k = 0; k < births.length; k += 2)
      e.resetSite(e.activeCount++, births[k], births[k + 1], e.totalMass / desired);
    return stats;
  }
}
