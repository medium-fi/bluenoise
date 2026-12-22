import { MassPriority } from './mass-priority.js';
import { GeometryOverflowError } from '../geometry/gpu-transport.js';
const candidateRadii = Float64Array.from({ length: 16 }, (_, trial) =>
  Math.sqrt((trial + 0.5) / 16)
);

// Return exactly the prefix of a stable full mass sort. Reaction proposals use
// only a small prefix of the overfilled cells. Partition first so the unused
// tail need not be sorted. An introspective fallback bounds adversarial work.
export function selectMassPrefix(indices, limit, raw, descending = false) {
  limit = Math.min(indices.length, Math.max(0, limit));
  if (!limit) {
    indices.length = 0;
    return indices;
  }
  const direction = descending ? -1 : 1;
  const compare = (a, b) => direction * (raw[4 * a] - raw[4 * b]) || a - b;
  if (indices.length <= 512 || limit >= indices.length / 2) {
    indices.sort(compare);
    indices.length = limit;
    return indices;
  }
  {
    let left = 0,
      right = indices.length - 1,
      budget = 2 * Math.ceil(Math.log2(indices.length));
    const rank = limit - 1;
    while (left < right) {
      if (--budget < 0) {
        indices.sort(compare);
        break;
      }
      const middle = (left + right) >>> 1;
      if (compare(indices[left], indices[middle]) > 0)
        [indices[left], indices[middle]] = [indices[middle], indices[left]];
      if (compare(indices[middle], indices[right]) > 0)
        [indices[middle], indices[right]] = [indices[right], indices[middle]];
      if (compare(indices[left], indices[middle]) > 0)
        [indices[left], indices[middle]] = [indices[middle], indices[left]];
      const pivot = indices[middle];
      let i = left,
        j = right;
      while (i <= j) {
        while (compare(indices[i], pivot) < 0) i++;
        while (compare(indices[j], pivot) > 0) j--;
        if (i <= j) {
          [indices[i], indices[j]] = [indices[j], indices[i]];
          i++;
          j--;
        }
      }
      if (rank <= j) right = j;
      else if (rank >= i) left = i;
      else break;
    }
  }
  indices.length = limit;
  return indices.sort(compare);
}

// Seed the thermal sampler by alternating local population changes and
// cell relaxation. Accept a move only when its measured cost improves.
export class SpacetimeStippler {
  constructor(engine, gpu) {
    this.engine = engine;
    this.gpu = gpu;
  }
  summarize(raw, anchors = this.anchors, points = this.engine.points) {
    const e = this.engine,
      n = e.activeCount,
      m = this.target;
    let cost = 0,
      penalty = 0,
      temporal = 0,
      rms = 0,
      maxError = 0;
    for (let i = 0; i < n; i++) {
      const mass = raw[4 * i],
        r = mass / m - 1;
      cost += raw[4 * i + 3];
      penalty += this.kappa * m * 0.5 * r * r;
      rms += r * r;
      maxError = Math.max(maxError, Math.abs(r));
      temporal +=
        this.proximal *
        m *
        ((points[2 * i] - anchors[2 * i]) ** 2 + (points[2 * i + 1] - anchors[2 * i + 1]) ** 2);
    }
    return {
      cost,
      penalty,
      temporal,
      merit: cost + penalty + temporal,
      capacityRms: Math.sqrt(rms / n),
      maxCapacityError: maxError,
    };
  }
  async measure() {
    const e = this.engine;
    this.gpu.streaming = false;
    return this.gpu.measure(e.points, e.powers, null, { target: this.target });
  }
  candidate(parent, raw) {
    const e = this.engine,
      m = this.target,
      mass = raw[4 * parent];
    if (mass <= 1e-8) return null;
    if (this.candidateFrame !== e.frame) {
      this.candidateFrame = e.frame;
      this.candidateCos ??= new Float64Array(16);
      this.candidateSin ??= new Float64Array(16);
      for (let trial = 0; trial < 16; trial++) {
        const angle = trial * 2.399963229728653 + e.frame * 0.37;
        this.candidateCos[trial] = Math.cos(angle);
        this.candidateSin[trial] = Math.sin(angle);
      }
    }
    const cx = e.points[2 * parent] + raw[4 * parent + 1] / mass,
      cy = e.points[2 * parent + 1] + raw[4 * parent + 2] / mass;
    const radius = Math.sqrt(mass / Math.max(e.densityAt(cx, cy), 0.02));
    let best = null,
      bestScore = 0;
    for (let trial = 0; trial < 16; trial++) {
      const r = radius * candidateRadii[trial] * 0.8;
      const x = cx + r * this.candidateCos[trial],
        y = cy + r * this.candidateSin[trial];
      if (x <= 0 || x >= e.width || y <= 0 || y >= e.height) continue;
      const rho = e.densityAt(x, y);
      if (rho <= 0) continue;
      // The unchanged parent is still in the index during candidate search.
      // It alone can disqualify a trial before a full nearest-site query.
      const threshold = Math.max(0.4, bestScore);
      if (
        (((x - e.points[2 * parent]) ** 2 + (y - e.points[2 * parent + 1]) ** 2) * rho) / m <=
        threshold
      )
        continue;
      const nearest = e.index.nearest(x, y, threshold, rho, m);
      if (nearest < 0) continue;
      const d2 = (x - e.points[2 * nearest]) ** 2 + (y - e.points[2 * nearest + 1]) ** 2,
        score = (d2 * rho) / m;
      if (score > 0.4 && score > bestScore) {
        bestScore = score;
        best = [x, y, rho];
      }
    }
    return best;
  }
  async resize(raw, desired) {
    const e = this.engine,
      n = e.activeCount,
      difference = desired - n,
      limit = Math.min(Math.abs(difference), Math.ceil(e.count * 0.025));
    if (Math.abs(difference) < Math.max(3, Math.ceil(n * 0.001)))
      return { raw, births: 0, deaths: 0 };
    const order =
      difference < 0
        ? selectMassPrefix(
            Array.from({ length: n }, (_, i) => i),
            limit,
            raw
          )
        : (this.massPriority ??= new MassPriority()).reset(raw, n);
    let births = 0,
      deaths = 0;
    if (difference < 0) {
      for (const i of order.slice(0, limit).sort((a, b) => b - a)) {
        e.removeSite(i);
        deaths++;
      }
    } else {
      e.index.build(e.points, null, n);
      e.birthIndex.build(e.points, e.powers, n);
      for (const parent of order) {
        if (births >= limit) break;
        const best = this.candidate(parent, raw);
        if (!best) continue;
        const i = e.activeCount++;
        const power =
          e.insertionPower(best[0], best[1], i, e.birthIndex) + (0.35 * this.target) / best[2];
        e.resetSite(i, best[0], best[1], this.target, power);
        e.index.insert(i);
        e.birthIndex.insert(i);
        births++;
      }
    }
    if (!births && !deaths) return { raw, births: 0, deaths: 0 };
    this.target = e.totalMass / e.activeCount;
    this.kappa = (4 * e.width * e.height) / e.activeCount;
    this.gpu.setCount(e.activeCount);
    this.anchors = e.points.slice(0, e.activeCount * 2);
    return { raw: await this.measure(), births, deaths };
  }
  async react(raw) {
    const e = this.engine,
      n = e.activeCount,
      m = this.target,
      low = [],
      high = [];
    for (let i = 0; i < n; i++) {
      if (raw[4 * i] < m * 0.55) low.push(i);
      if (raw[4 * i] > m * 0.95) high.push(i);
    }
    const limit = Math.min(low.length, high.length, Math.ceil(n * 0.06));
    if (!limit) return { raw, count: 0, rejected: false };
    selectMassPrefix(low, limit, raw);
    selectMassPrefix(high, limit, raw, true);
    const original = e.points.slice(0, n * 2),
      weights = e.powers.slice(0, n),
      ids = e.ids.slice(0, n),
      empty = e.empty.slice(0, n),
      anchors = this.anchors.slice(),
      before = this.summarize(raw);

    let count = 0;
    e.index.build(e.points, null, n);
    e.birthIndex.build(e.points, e.powers, n);
    for (let k = 0; k < limit; k++) {
      const dead = low[k],
        parent = high[k],
        mass = raw[4 * parent];
      const a = raw[4 * dead] / m,
        b = mass / m;
      const predictedGain =
        this.kappa * m * 0.5 * ((a - 1) ** 2 + (b - 1) ** 2 - 2 * (b * 0.5 - 1) ** 2);
      if (predictedGain < 2 * this.birthPrice) continue;
      const best = this.candidate(parent, raw);
      if (!best) continue;
      e.index.remove(dead);
      e.birthIndex.remove(dead);
      const power = e.insertionPower(best[0], best[1], dead, e.birthIndex) + (0.35 * m) / best[2];
      e.resetSite(dead, best[0], best[1], m, power);
      this.anchors[2 * dead] = best[0];
      this.anchors[2 * dead + 1] = best[1];
      e.index.insert(dead);
      e.birthIndex.insert(dead);
      count++;
    }
    if (!count) return { raw, count: 0, rejected: false };
    let candidate;
    try {
      candidate = await this.measure();
    } catch (error) {
      if (!(error instanceof GeometryOverflowError)) throw error;
      this.geometryRejections = (this.geometryRejections ?? 0) + 1;
    }
    if (candidate) {
      const after = this.summarize(candidate),
        price = count * 2 * this.birthPrice;
      if (after.merit + price <= before.merit) {
        return {
          raw: candidate,
          count,
          rejected: false,
          gain: before.merit - after.merit - price,
        };
      }
    }
    e.points.set(original);
    e.powers.set(weights);
    e.ids.set(ids);
    e.empty.set(empty);
    this.anchors.set(anchors);
    return {
      raw: await this.measure(),
      count: 0,
      rejected: true,
    };
  }
  async refine() {
    const g = this.gpu,
      e = this.engine,
      n = e.activeCount;
    g.streaming = true;
    const readback = g.readback;
    g.device.queue.writeBuffer(g.tree, (g.nodes + g.side * g.side + n) * 4, new Uint32Array(2));
    g.setParams(this.target, this.proximal, this.target / this.kappa);
    const encoder = g.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setBindGroup(0, g.group);
    // Anchors remain fixed through this causal timestep, across all rounds.
    const anchorData = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      anchorData[i] = this.anchors[2 * i];
      anchorData[n + i] = this.anchors[2 * i + 1];
    }
    g.device.queue.writeBuffer(g.work, n * 4 * 4, anchorData);
    for (let round = 0; round < this.rounds; round++) {
      if (round) g.geometry(pass);
      g.dispatch(pass, 'streamInit');
      for (let k = 0; k < 12; k++) g.dispatch(pass, k % 2 ? 'timeB' : 'timeA');
      g.dispatch(pass, 'timePropose');
      g.dispatch(pass, 'timeCommit');
    }
    g.geometry(pass);
    pass.end();
    encoder.copyBufferToBuffer(g.sites, 0, readback, 0, n * 16);
    encoder.copyBufferToBuffer(g.moments, 0, readback, n * 16, n * 16);
    encoder.copyBufferToBuffer(g.tree, (g.nodes + g.side * g.side + n) * 4, readback, n * 32, 8);
    g.device.queue.submit([encoder.finish()]);
    const bytes = n * 32 + 8;
    await readback.mapAsync(GPUMapMode.READ, 0, bytes);
    const buffer = readback.getMappedRange(0, bytes),
      points = new Float32Array(buffer, 0, n * 4),
      raw = new Float32Array(buffer.slice(n * 16, n * 32)),
      overflow = new Uint32Array(buffer, n * 32, 2).slice();
    for (let i = 0; i < n; i++) {
      e.points[2 * i] = points[4 * i];
      e.points[2 * i + 1] = points[4 * i + 1];
      e.powers[i] = points[4 * i + 2];
    }
    readback.unmap();
    if (overflow[0]) {
      g.cachedGeometryValid = false;
      throw new GeometryOverflowError('Spacetime', overflow[0], overflow[1]);
    }
    return raw;
  }
  async process(gray, settings = {}) {
    const e = this.engine,
      g = this.gpu,
      start = performance.now();
    this.geometryRejections = 0;
    if (!e.prepare(gray, { ...settings, mode: 'lloyd', managePopulation: false })) {
      this.cached = null;
      this.cacheValid = false;
      e.metrics = {
        analytic: true,
        capacityRms: 0,
        transportCost: 0,
        inputLag: 0,
        phase: 'spacetime',
        model: 'proximal-unbalanced',
        births: 0,
      };
      return new Float32Array();
    }
    let n = e.activeCount;
    this.target = e.totalMass / n;
    this.kappa = (4 * e.width * e.height) / n;
    this.proximal = (0.08 * 33) / Math.max(8, Math.min(200, settings.dt ?? 33));
    this.rounds = Math.max(1, Math.min(4, settings.cycles ?? 2));
    this.anchors = e.points.slice(0, n * 2);
    g.streaming = false;
    g.setCount(n);
    // prepare(mode:lloyd, managePopulation:false) changes only density unless
    // it initializes a new population. nextId detects that reset even when
    // the new point count happens to match the previous one.
    const reuseGeometry =
      this.cacheValid &&
      this.cached?.length === n * 4 &&
      this.cachedNextId === e.nextId &&
      g.cachedGeometryValid;
    const prepared = performance.now();
    let raw =
      reuseGeometry && e.densityChange === 0
        ? this.cached
        : await g.measure(e.points, e.powers, e.density, { target: this.target });
    const measured = performance.now();
    const desired = Math.max(
      1,
      Math.min(e.count, Math.round((e.count * e.totalMass) / (e.width * e.height)))
    );
    const population = await this.resize(raw, desired);
    raw = population.raw;
    n = e.activeCount;
    this.birthPrice = 0.06 * this.kappa * this.target;
    const resized = performance.now(),
      reaction = await this.react(raw);
    raw = reaction.raw;
    const reacted = performance.now();
    let backtracks = 0;
    const before = this.summarize(raw);
    const oldPoints = e.points.slice(0, n * 2),
      oldWeights = e.powers.slice(0, n);
    let candidate,
      after,
      accepted = false,
      problem,
      trialOverflow = false;
    g.device.pushErrorScope('validation');
    try {
      try {
        candidate = await this.refine();
      } catch (error) {
        if (!(error instanceof GeometryOverflowError)) throw error;
        trialOverflow = true;
        this.geometryRejections++;
      }
      after = candidate ? this.summarize(candidate) : before;
      accepted = !!candidate && after.merit <= before.merit * (1 + 1e-6);
      if (!accepted) {
        const proposed = e.points.slice(0, n * 2),
          proposedWeights = e.powers.slice(0, n);
        for (const step of [0.5, 0.25]) {
          backtracks++;
          for (let i = 0; i < n * 2; i++)
            e.points[i] = oldPoints[i] + step * (proposed[i] - oldPoints[i]);
          for (let i = 0; i < n; i++)
            e.powers[i] = oldWeights[i] + step * (proposedWeights[i] - oldWeights[i]);
          // Invalid intermediate GPU values cannot define a backtracking ray.
          if (
            trialOverflow &&
            (!e.points.subarray(0, n * 2).every(Number.isFinite) ||
              !e.powers.subarray(0, n).every(Number.isFinite))
          )
            continue;
          try {
            candidate = await this.measure();
          } catch (error) {
            if (!(error instanceof GeometryOverflowError)) throw error;
            this.geometryRejections++;
            continue;
          }
          after = this.summarize(candidate);
          if (after.merit <= before.merit * (1 + 1e-6)) {
            accepted = true;
            break;
          }
        }
      }
      if (accepted) raw = candidate;
      else {
        e.points.set(oldPoints);
        e.powers.set(oldWeights);
        after = before;
      }
    } finally {
      problem = await g.device.popErrorScope();
    }
    if (problem) throw Error(problem.message);
    for (let i = 0; i < n; i++) {
      e.mass[i] = raw[4 * i];
      e.sx[i] = raw[4 * i + 1] + e.points[2 * i] * e.mass[i];
      e.sy[i] = raw[4 * i + 2] + e.points[2 * i + 1] * e.mass[i];
    }
    this.cached = raw;
    this.cacheValid = accepted;
    this.cachedNextId = e.nextId;
    e.metrics = {
      ...after,
      timing: {
        prepare: prepared - start,
        measure: measured - prepared,
        resize: resized - measured,
        react: reacted - resized,
        refine: performance.now() - reacted,
      },
      backtracks,
      geometryRejections: this.geometryRejections,
      transportCost: after.cost / e.totalMass,
      analytic: true,
      inputLag: 0,
      phase: 'spacetime',
      model: 'proximal-unbalanced',
      births: reaction.count + population.births,
      deaths: reaction.count + population.deaths,
      reactionRejected: reaction.rejected,
      reactionGain: reaction.gain ?? 0,
      pairedReactions: reaction.count,
      stepAccepted: accepted,
      meritBefore: before.merit,
      meritAfter: after.merit,
    };
    // Render only the state whose objective was checked, with identical marks.
    e.frame++;
    const output = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      output[3 * i] = e.points[2 * i] / e.width;
      output[3 * i + 1] = e.points[2 * i + 1] / e.height;
      output[3 * i + 2] = e.fixedRadius / e.width;
    }
    return output;
  }
}
