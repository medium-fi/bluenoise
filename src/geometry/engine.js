// Pure numerical core, shared by the worker and deterministic tests.
export function random(seed = 42) {
  return () => {
    seed |= 0;
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

// Bridson Poisson-disk sampling, followed by uniform thinning to the requested budget.
// Generate the full domain before thinning, so the initial frontier cannot bias the result.
export function poissonPoints(width, height, count, seed = 42, scale = 0.7) {
  const rng = random(seed),
    radius = Math.sqrt((width * height) / count) * scale;
  const cell = radius / Math.SQRT2,
    cols = Math.ceil(width / cell),
    rows = Math.ceil(height / cell);
  const grid = new Int32Array(cols * rows).fill(-1),
    points = [],
    active = [];
  function add(x, y) {
    const index = points.length;
    points.push([x, y]);
    active.push(index);
    grid[Math.floor(y / cell) * cols + Math.floor(x / cell)] = index;
  }
  add(rng() * width, rng() * height);
  while (active.length) {
    const ai = Math.floor(rng() * active.length),
      p = points[active[ai]];
    let found = false;
    for (let attempt = 0; attempt < 20; attempt++) {
      const angle = rng() * Math.PI * 2,
        distance = radius * Math.sqrt(1 + 3 * rng());
      const x = p[0] + Math.cos(angle) * distance,
        y = p[1] + Math.sin(angle) * distance;
      if (x < 0 || x >= width || y < 0 || y >= height) continue;
      const gx = Math.floor(x / cell),
        gy = Math.floor(y / cell);
      let good = true;
      for (let yy = Math.max(0, gy - 2); yy <= Math.min(rows - 1, gy + 2) && good; yy++) {
        for (let xx = Math.max(0, gx - 2); xx <= Math.min(cols - 1, gx + 2); xx++) {
          const j = grid[yy * cols + xx];
          if (j >= 0 && (points[j][0] - x) ** 2 + (points[j][1] - y) ** 2 < radius ** 2) {
            good = false;
            break;
          }
        }
      }
      if (good) {
        add(x, y);
        found = true;
        break;
      }
    }
    if (!found) {
      active[ai] = active[active.length - 1];
      active.pop();
    }
  }
  if (points.length < count) return poissonPoints(width, height, count, seed + 1, scale * 0.92);
  for (let i = points.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [points[i], points[j]] = [points[j], points[i]];
  }
  return new Float32Array(points.slice(0, count).flat());
}

export class SpatialIndex {
  constructor(width, height, count) {
    this.cell = Math.sqrt((width * height) / count) * 2;
    this.cols = Math.ceil(width / this.cell);
    this.rows = Math.ceil(height / this.cell);
    this.heads = new Int32Array(this.cols * this.rows);
    this.next = new Int32Array(count);
  }
  build(points, powers = null, count = points.length / 2) {
    this.points = points;
    this.powers = powers;
    this.count = count;
    this.maxPower = 0;
    this.heads.fill(-1);
    for (let i = 0; i < count; i++) {
      if (powers) this.maxPower = Math.max(this.maxPower, powers[i]);
      const gx = clamp(Math.floor(points[2 * i] / this.cell), 0, this.cols - 1),
        gy = clamp(Math.floor(points[2 * i + 1] / this.cell), 0, this.rows - 1);
      const k = gy * this.cols + gx;
      this.next[i] = this.heads[k];
      this.heads[k] = i;
    }
  }
  insert(i) {
    const gx = clamp(Math.floor(this.points[2 * i] / this.cell), 0, this.cols - 1);
    const gy = clamp(Math.floor(this.points[2 * i + 1] / this.cell), 0, this.rows - 1);
    const k = gy * this.cols + gx;
    this.next[i] = this.heads[k];
    this.heads[k] = i;
    this.count = Math.max(this.count, i + 1);
    if (this.powers) this.maxPower = Math.max(this.maxPower, this.powers[i]);
  }
  remove(i) {
    // Unlink BEFORE changing the point coordinates. maxPower may remain a
    // conservative upper bound; keeping it cannot invalidate search pruning.
    const gx = clamp(Math.floor(this.points[2 * i] / this.cell), 0, this.cols - 1);
    const gy = clamp(Math.floor(this.points[2 * i + 1] / this.cell), 0, this.rows - 1);
    const k = gy * this.cols + gx;
    let previous = -1;
    for (let j = this.heads[k]; j >= 0; j = this.next[j]) {
      if (j === i) {
        if (previous < 0) this.heads[k] = this.next[j];
        else this.next[previous] = this.next[j];
        this.next[j] = -1;
        return;
      }
      previous = j;
    }
  }
  nearestPair(x, y, result) {
    const cx = clamp(Math.floor(x / this.cell), 0, this.cols - 1),
      cy = clamp(Math.floor(y / this.cell), 0, this.rows - 1);
    let first = -1,
      second = -1,
      d1 = Infinity,
      d2 = Infinity;
    for (let r = 0; r < Math.max(this.cols, this.rows); r++) {
      const x0 = Math.max(0, cx - r),
        x1 = Math.min(this.cols - 1, cx + r),
        y0 = Math.max(0, cy - r),
        y1 = Math.min(this.rows - 1, cy + r);
      for (let gy = y0; gy <= y1; gy++) {
        // Visit the perimeter directly. Scanning each enclosing square and
        // skipping its interior costs cubic loop work across expanding rings.
        // Preserve the previous row/column traversal order, including ties.
        const edgeRow = Math.abs(gy - cy) === r;
        const firstX = edgeRow ? x0 : cx - r,
          lastX = edgeRow ? x1 : cx + r,
          stepX = edgeRow ? 1 : Math.max(1, 2 * r);
        for (let gx = firstX; gx <= lastX; gx += stepX) {
          if (gx < 0 || gx >= this.cols) continue;
          for (let i = this.heads[gy * this.cols + gx]; i >= 0; i = this.next[i]) {
            const d =
              (x - this.points[i * 2]) ** 2 +
              (y - this.points[i * 2 + 1]) ** 2 -
              (this.powers ? this.powers[i] : 0);
            if (d < d1 || (d === d1 && i < first)) {
              second = first;
              d2 = d1;
              first = i;
              d1 = d;
            } else if (d < d2 || (d === d2 && i < second)) {
              second = i;
              d2 = d;
            }
          }
        }
      }
      const bound = Math.min(
        x0 === 0 ? Infinity : x - x0 * this.cell,
        x1 === this.cols - 1 ? Infinity : (x1 + 1) * this.cell - x,
        y0 === 0 ? Infinity : y - y0 * this.cell,
        y1 === this.rows - 1 ? Infinity : (y1 + 1) * this.cell - y
      );
      if (second >= 0 && d2 <= bound * bound - this.maxPower) break;
    }
    result[0] = first;
    result[1] = second;
    result[2] = d1;
    result[3] = d2;
    return result;
  }
  // Optional score threshold: return -1 as soon as any site proves that the
  // nearest separation score cannot exceed it. Otherwise return the exact
  // nearest site as usual. Use the caller's operation order to preserve ties.
  nearest(x, y, rejectScore = -Infinity, density = 1, mass = 1) {
    if (!this.count) return -1;
    const cx = clamp(Math.floor(x / this.cell), 0, this.cols - 1),
      cy = clamp(Math.floor(y / this.cell), 0, this.rows - 1);
    let best = -1,
      dist = Infinity;
    for (let r = 0; r < Math.max(this.cols, this.rows); r++) {
      const x0 = Math.max(0, cx - r),
        x1 = Math.min(this.cols - 1, cx + r),
        y0 = Math.max(0, cy - r),
        y1 = Math.min(this.rows - 1, cy + r);
      for (let gy = y0; gy <= y1; gy++) {
        const edgeRow = Math.abs(gy - cy) === r;
        const firstX = edgeRow ? x0 : cx - r,
          lastX = edgeRow ? x1 : cx + r;
        const stepX = edgeRow ? 1 : Math.max(1, 2 * r);
        for (let gx = firstX; gx <= lastX; gx += stepX) {
          if (gx < 0 || gx >= this.cols) continue;
          for (let i = this.heads[gy * this.cols + gx]; i >= 0; i = this.next[i]) {
            const d =
              (x - this.points[i * 2]) ** 2 +
              (y - this.points[i * 2 + 1]) ** 2 -
              (this.powers ? this.powers[i] : 0);
            if (d < dist) {
              dist = d;
              best = i;
              if ((d * density) / mass <= rejectScore) return -1;
            }
          }
        }
      }
      const bound = Math.min(
        x0 === 0 ? Infinity : x - x0 * this.cell,
        x1 === this.cols - 1 ? Infinity : (x1 + 1) * this.cell - x,
        y0 === 0 ? Infinity : y - y0 * this.cell,
        y1 === this.rows - 1 ? Infinity : (y1 + 1) * this.cell - y
      );
      // A Euclidean stopping bound is WRONG for power diagrams: a farther site
      // can win through its weight. Bound all unvisited sites using maxPower.
      if (best >= 0 && dist <= bound * bound - this.maxPower) break;
    }
    return best;
  }
}

// Each cell has the same target mass. Its power weight affects only
// the transport calculation. All marks share a single radius.
export class StippleEngine {
  constructor(width = 256, height = 192, count = 10000, seed = 42) {
    this.width = width;
    this.height = height;
    this.count = count;
    this.seed = seed;
    this.rng = random(seed);
    this.activeCount = 0;
    this.frame = 0;
    this.previous = null;
    this.points = new Float32Array(count * 2);
    this.powers = new Float64Array(count);
    this.mass = new Float64Array(count);
    this.sx = new Float64Array(count);
    this.sy = new Float64Array(count);
    this.bm = new Float64Array(count);
    this.bx = new Float64Array(count);
    this.by = new Float64Array(count);
    this.empty = new Uint16Array(count);
    this.ids = new Uint32Array(count);
    this.nextId = 1;
    this.density = new Float32Array(width * height);
    this.cdf = new Float64Array(width * height);
    this.index = new SpatialIndex(width, height, count);
    this.birthIndex = new SpatialIndex(width, height, count);
    this.initialSites = poissonPoints(width, height, count, seed);
    this.fixedRadius = 0.33 * Math.sqrt((width * height) / count);
    this.metrics = { capacityRms: 0, transportCost: 0, batches: 0 };
  }
  densityAt(x, y) {
    return this.density[
      clamp(Math.floor(y), 0, this.height - 1) * this.width +
        clamp(Math.floor(x), 0, this.width - 1)
    ];
  }
  inherit(other) {
    if (this.width !== other.width || this.height !== other.height || this.count !== other.count)
      return false;
    for (const key of ['points', 'powers', 'mass', 'sx', 'sy', 'empty', 'ids', 'density', 'cdf'])
      this[key].set(other[key]);
    for (const key of ['activeCount', 'frame', 'nextId', 'totalMass']) this[key] = other[key];
    this.previous = other.previous?.slice() || null;
    this.rng = other.rng;
    return true;
  }
  sampleDensity() {
    const target = this.rng() * this.totalMass;
    let lo = 0,
      hi = this.cdf.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (this.cdf[mid] <= target) lo = mid + 1;
      else hi = mid;
    }
    return [(lo % this.width) + this.rng(), Math.floor(lo / this.width) + this.rng()];
  }
  resetSite(i, x, y, targetMass, power = 0) {
    this.points[i * 2] = x;
    this.points[i * 2 + 1] = y;
    this.powers[i] = power;
    this.mass[i] = targetMass;
    this.sx[i] = x * targetMass;
    this.sy[i] = y * targetMass;
    this.empty[i] = 0;
    this.ids[i] = this.nextId++;
  }
  insertionPower(x, y, exclude = -1, index = null) {
    // Match the existing power envelope at the insertion point. A literal zero
    // has no geometric meaning: weights have an arbitrary common offset, and
    // local weights can be far from the mean even in a zero-mean gauge.
    if (index) {
      const j = index.nearest(x, y);
      if (j >= 0)
        return this.powers[j] - (x - this.points[j * 2]) ** 2 - (y - this.points[j * 2 + 1]) ** 2;
    }
    let cost = Infinity;
    for (let j = 0; j < this.activeCount; j++) {
      if (j === exclude) continue;
      const dx = x - this.points[j * 2],
        dy = y - this.points[j * 2 + 1];
      cost = Math.min(cost, dx * dx + dy * dy - this.powers[j]);
    }
    return Number.isFinite(cost) ? -cost : 0;
  }
  removeSite(i) {
    const last = --this.activeCount;
    this.points[i * 2] = this.points[last * 2];
    this.points[i * 2 + 1] = this.points[last * 2 + 1];
    for (const a of [this.powers, this.mass, this.sx, this.sy, this.empty, this.ids])
      a[i] = a[last];
  }
  initialize(targetCount) {
    this.activeCount = 0;
    // Blue-noise candidates are thinned by density only for the initial guess.
    // They are free to move thereafter; no threshold texture produces the output.
    const targetMass = this.totalMass / Math.max(1, targetCount);
    for (let i = 0; i < this.count && this.activeCount < targetCount; i++) {
      const x = this.initialSites[i * 2],
        y = this.initialSites[i * 2 + 1];
      if (this.rng() < this.densityAt(x, y)) this.resetSite(this.activeCount++, x, y, targetMass);
    }
    this.index.build(this.points, null, this.activeCount);
    while (this.activeCount < targetCount) {
      const p = this.bestCandidate();
      this.resetSite(this.activeCount++, p[0], p[1], targetMass);
      this.index.insert(this.activeCount - 1);
    }
  }
  bestCandidate() {
    let best,
      bestDistance = -1;
    for (let k = 0; k < 10; k++) {
      const p = this.sampleDensity(),
        j = this.index.nearest(p[0], p[1]);
      const d =
        j < 0
          ? 1
          : ((p[0] - this.points[j * 2]) ** 2 + (p[1] - this.points[j * 2 + 1]) ** 2) *
            this.densityAt(p[0], p[1]);
      if (d > bestDistance) {
        bestDistance = d;
        best = p;
      }
    }
    return best;
  }
  updatePopulation(targetCount, deadband = 3) {
    if (!this.activeCount) {
      this.initialize(targetCount);
      return;
    }
    // Keep identities while matching total ink. A small count deadband prevents
    // exposure noise from repeatedly creating and deleting a single dot.
    if (Math.abs(targetCount - this.activeCount) < deadband) return;
    const limit = Math.max(8, Math.ceil(this.count * 0.025));
    if (targetCount < this.activeCount) {
      const candidates = Array.from({ length: this.activeCount }, (_, i) => i);
      candidates.sort(
        (a, b) =>
          this.densityAt(this.points[a * 2], this.points[a * 2 + 1]) -
            this.densityAt(this.points[b * 2], this.points[b * 2 + 1]) ||
          this.mass[a] - this.mass[b]
      );
      // Remove descending indices so swapping with the last slot is safe.
      candidates
        .slice(0, Math.min(limit, this.activeCount - targetCount))
        .sort((a, b) => b - a)
        .forEach((i) => this.removeSite(i));
    } else {
      const end = Math.min(targetCount, this.activeCount + limit),
        targetMass = this.totalMass / end;
      this.index.build(this.points, null, this.activeCount);
      this.birthIndex.build(this.points, this.powers, this.activeCount);
      while (this.activeCount < end) {
        const p = this.bestCandidate(),
          power = this.insertionPower(p[0], p[1], -1, this.birthIndex);
        this.resetSite(this.activeCount++, p[0], p[1], targetMass, power);
        this.index.insert(this.activeCount - 1);
        this.birthIndex.insert(this.activeCount - 1);
      }
    }
  }
  accumulate() {
    this.bm.fill(0);
    this.bx.fill(0);
    this.by.fill(0);
    this.index.build(this.points, this.powers, this.activeCount);
    const w = this.width,
      h = this.height;
    let cost = 0;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const rho = this.density[y * w + x];
        if (rho <= 0) continue;
        const px = x + 0.5,
          py = y + 0.5,
          j = this.index.nearest(px, py);
        this.bm[j] += rho;
        this.bx[j] += px * rho;
        this.by[j] += py * rho;
        cost += rho * ((px - this.points[j * 2]) ** 2 + (py - this.points[j * 2 + 1]) ** 2);
      }
    return cost / Math.max(1e-9, this.totalMass);
  }
  updateWeights(masses, gain = 0.12) {
    const n = this.activeCount,
      target = this.totalMass / n;
    const meanArea = (this.width * this.height) / n;
    let mean = 0;
    for (let i = 0; i < n; i++) {
      // Gradient ascent on the transport dual: dF/dw_i = target - m_i.
      // Scale by mean cell area to express the step in squared-distance units.
      this.powers[i] += gain * meanArea * clamp(1 - masses[i] / target, -2, 1);
      mean += this.powers[i];
    }
    mean /= n;
    for (let i = 0; i < n; i++) this.powers[i] -= mean; // Fix the additive gauge.
  }
  moveToStatistics(rate = 1, maxMove = 1.25) {
    for (let i = 0; i < this.activeCount; i++) {
      if (this.mass[i] <= 1e-8) continue;
      const dx = this.sx[i] / this.mass[i] - this.points[i * 2],
        dy = this.sy[i] / this.mass[i] - this.points[i * 2 + 1];
      const step = Math.min(rate, maxMove / (Math.hypot(dx, dy) || 1));
      this.points[i * 2] = clamp(this.points[i * 2] + dx * step, 0.05, this.width - 0.05);
      this.points[i * 2 + 1] = clamp(
        this.points[i * 2 + 1] + dy * step,
        0.05,
        this.height - 0.05
      );
    }
  }
  tidy({ balance = true } = {}) {
    if (!this.activeCount) return;
    const n = this.activeCount;
    // Four full raster passes estimate the weights before moving the sites.
    for (let pass = 0; pass < 4; pass++) {
      this.metrics.transportCost = this.accumulate();
      if (balance) this.updateWeights(this.bm, 0.12);
    }
    this.mass.set(this.bm);
    this.sx.set(this.bx);
    this.sy.set(this.by);
    this.moveToStatistics(0.65);
    this.metrics.batches = 4;
    const target = this.totalMass / n;
    let error = 0;
    for (let i = 0; i < n; i++) error += (this.mass[i] / target - 1) ** 2;
    this.metrics.capacityRms = Math.sqrt(error / n);
  }
  measure() {
    // Measure the cells again at their final positions.
    if (!this.activeCount) return { capacityRms: 0, transportCost: 0 };
    const transportCost = this.accumulate(),
      target = this.totalMass / this.activeCount;
    let error = 0;
    for (let i = 0; i < this.activeCount; i++) error += (this.bm[i] / target - 1) ** 2;
    return { capacityRms: Math.sqrt(error / this.activeCount), transportCost };
  }
  prepare(
    gray,
    {
      ink = 1,
      populationDeadband = 3,
      managePopulation = true,
      resetOnCut = true,
      inputVersion,
    } = {}
  ) {
    const w = this.width,
      h = this.height;
    // An explicit caller-owned version identifies immutable luminance input.
    // Ink is a separate density transform; population work still runs on hits.
    const versioned = Number.isSafeInteger(inputVersion) && inputVersion >= 0;
    if (versioned && this.preparedInputVersion === inputVersion && this.preparedInk === ink) {
      this.densityChange = 0;
      if (this.totalMass < 1e-7) {
        this.activeCount = 0;
        this.previous = null;
        this.metrics.capacityRms = 0;
        return false;
      }
      if (managePopulation || !this.activeCount)
        this.updatePopulation(
          clamp(Math.round((this.count * this.totalMass) / (w * h)), 1, this.count),
          populationDeadband
        );
      return true;
    }
    this.preparedInputVersion = versioned ? inputVersion : undefined;
    this.preparedInk = ink;
    let sum = 0,
      change = 0;
    for (let i = 0; i < gray.length; i++) {
      const rho = Math.fround(clamp((1 - gray[i]) * ink, 0, 1));
      change += Math.abs(rho - this.density[i]);
      this.density[i] = rho;
      sum += rho;
      this.cdf[i] = sum;
    }
    this.totalMass = sum;
    this.densityChange = change;
    if (sum < 1e-7) {
      this.activeCount = 0;
      this.previous = null;
      this.metrics.capacityRms = 0;
      return false;
    }
    const targetCount = clamp(Math.round((this.count * sum) / (w * h)), 1, this.count);
    const halfW = w / 2,
      halfH = h / 2,
      half = new Float32Array(halfW * halfH);
    let difference = 0;
    for (let y = 0; y < halfH; y++)
      for (let x = 0; x < halfW; x++) {
        const i = y * 2 * w + x * 2,
          k = y * halfW + x;
        half[k] = (gray[i] + gray[i + 1] + gray[i + w] + gray[i + w + 1]) / 4;
        if (this.previous) difference += Math.abs(half[k] - this.previous[k]);
      }
    if (resetOnCut && this.previous && difference / half.length > 0.24) {
      this.activeCount = 0;
      this.previous = null;
    }
    if (managePopulation || !this.activeCount)
      this.updatePopulation(targetCount, populationDeadband);
    this.previous = half;
    return true;
  }
  finish() {
    const w = this.width,
      h = this.height;
    // Relocate only unsupported sites (e.g. newly uncovered background). This
    // is topology repair, not frame-by-frame random reseeding or dot fading.
    const targetMass = this.totalMass / this.activeCount;
    const repair = [];
    for (let i = 0; i < this.activeCount; i++) {
      this.empty[i] =
        this.densityAt(this.points[i * 2], this.points[i * 2 + 1]) < 0.001 &&
        this.mass[i] < targetMass * 0.2
          ? this.empty[i] + 1
          : 0;
      if (this.empty[i] >= 6) repair.push(i);
    }
    if (repair.length) {
      this.index.build(this.points, null, this.activeCount);
      this.birthIndex.build(this.points, this.powers, this.activeCount);
      for (const i of repair) {
        const p = this.bestCandidate();
        this.index.remove(i);
        this.birthIndex.remove(i);
        const power = this.insertionPower(p[0], p[1], i, this.birthIndex);
        this.resetSite(i, p[0], p[1], targetMass, power);
        this.index.insert(i);
        this.birthIndex.insert(i);
      }
    }
    this.frame++;
    const output = new Float32Array(this.activeCount * 3);
    // Third component is deliberately a shared constant, independent of image,
    // cell mass, power weight, point identity, age, and animation time.
    for (let i = 0; i < this.activeCount; i++) {
      output[i * 3] = this.points[i * 2] / w;
      output[i * 3 + 1] = this.points[i * 2 + 1] / h;
      output[i * 3 + 2] = this.fixedRadius / w;
    }
    return output;
  }
  process(gray, settings = {}) {
    if (!this.prepare(gray, settings)) return new Float32Array();
    this.tidy(settings);
    return this.finish();
  }
}
