import { GeometryOverflowError } from '../geometry/gpu-transport.js';
import { random } from '../geometry/engine.js';
import { baoabShader } from './baoab-shader.js';

const tolerance = { rms: 0.00025, max: 0.01 };

// The force is the envelope gradient of the soft-capacity transport cost.
// Only velocities are thermostatted. Cell weights are solved at each step.
export class AdaptiveBAOAB {
  constructor(engine, gpu) {
    this.engine = engine;
    this.gpu = gpu;
    this.ids = new Uint32Array();
    this.state = new Float32Array();
    this.step = 0;
    this.simulationTime = 0;
    this.ready = false;
    const rng = random(engine.seed ^ 0xa511e9b3);
    this.normal = () =>
      Math.sqrt(-2 * Math.log(Math.max(rng(), 1e-12))) * Math.cos(2 * Math.PI * rng());
  }
  async initialize() {
    const g = this.gpu,
      d = g.device,
      n = this.engine.count,
      S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    this.params = g.buffer(48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.dynamics = g.buffer(n * 16, S);
    this.identities = g.buffer(n * 4, S);
    this.control = g.buffer(32, S);
    this.readback = g.buffer(n * 48 + 8 * 18, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const module = d.createShaderModule({ code: baoabShader(g.forceStopOffset) }),
      info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length) throw Error(errors.map((m) => m.message).join('\n'));
    const layout = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        ...[1, 2, 3, 4, 5].map((binding) => ({
          binding,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        })),
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [layout] });
    this.pipelines = {};
    for (const entryPoint of [
      'begin',
      'recenter',
      'finish',
      'refresh',
      'repair',
      'weights',
      'assess',
      'blockInit',
      'blockA',
      'blockB',
      'linearMass',
      'startPatch',
      'completePatch',
    ])
      this.pipelines[entryPoint] = await d.createComputePipelineAsync({
        layout: pipelineLayout,
        compute: { module, entryPoint },
      });
    this.group = d.createBindGroup({
      layout,
      entries: [
        this.params,
        g.sites,
        g.moments,
        g.work,
        this.dynamics,
        g.edges,
        this.identities,
        this.control,
      ].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }
  async solve(kind, rounds = this.forceRounds, weightRate = 1, reuseGeometry = false) {
    const g = this.gpu,
      d = g.device,
      e = this.engine,
      n = e.activeCount,
      p = this.parameters;
    const raw = new ArrayBuffer(48);
    new Uint32Array(raw).set([n, this.step, e.seed >>> 0, 0]);
    new Float32Array(raw)[3] = weightRate;
    new Float32Array(raw).set(
      [e.width, e.height, p.h, p.decay, p.scale, p.noise, p.target / p.kappa, p.target],
      4
    );
    d.queue.writeBuffer(this.params, 0, raw);
    g.streaming = false;
    g.setParams(p.target, 0, p.target / p.kappa);
    d.pushErrorScope('validation');
    const encoder = d.createCommandEncoder();
    let passes = 0;
    const own = (name) => {
      const pass = encoder.beginComputePass();
      pass.setBindGroup(0, this.group);
      pass.setPipeline(this.pipelines[name]);
      const single = ['assess', 'startPatch', 'completePatch'].includes(name);
      pass.dispatchWorkgroups(single ? 1 : Math.ceil(n / 64));
      pass.end();
    };
    const geometry = () => {
      const pass = encoder.beginComputePass();
      pass.setBindGroup(0, g.group);
      g.geometry(pass);
      pass.end();
      encoder.copyBufferToBuffer(
        g.tree,
        (g.nodes + g.side * g.side + n) * 4,
        this.readback,
        n * 48 + 8 * passes++,
        8
      );
    };
    if (kind === 'step') own('begin');
    if (reuseGeometry) {
      if (kind === 'step' || !g.cachedGeometryValid) throw Error('Invalid BAOAB geometry reuse');
      this.work.reusedForceGeometry++;
    } else geometry();
    // Keep the pressure solve global. Skip expensive polygon clips only on
    // inner rounds. The penultimate update rebuilds every cell, then the last
    // round tests that result and takes a full correction if necessary.
    const patch = reuseGeometry && rounds >= 6;
    if (patch) {
      own('startPatch');
      this.work.localRounds = (this.work.localRounds ?? 0) + rounds - 2;
    }
    const updateWeights = (sweeps) => {
      const pass = encoder.beginComputePass();
      pass.setBindGroup(0, this.group);
      pass.setPipeline(this.pipelines.blockInit);
      pass.dispatchWorkgroups(Math.ceil(n / 64));
      for (let k = 0; k < sweeps; k++) {
        pass.setPipeline(this.pipelines[k % 2 ? 'blockB' : 'blockA']);
        pass.dispatchWorkgroups(Math.ceil(n / 64));
      }
      pass.end();
      own('weights');
    };
    // In live transport the first two moves share a diagram with their
    // pressure updates. Reclip after the last pressure update. The final
    // impulse uses this frozen partition in the new local coordinates.
    // With substeps, recompute the cells after each move.
    if (kind === 'step' && this.sourceMemory && n > 2) {
      for (let k = 0; k < 3; k++) {
        updateWeights(12);
        if (!this.driven || k === 2) geometry();
        own('recenter');
        if (!this.driven || k < 2) geometry();
      }
      if (this.driven) rounds = 0;
    }
    for (let round = 0; round < rounds; round++) {
      if (!patch || round === rounds - 1) own('assess');
      const sweeps = patch && round < rounds - 1 ? 8 : this.linearSweeps;
      updateWeights(sweeps);
      if (patch && round < rounds - 2) own('linearMass');
      if (patch && round === rounds - 2) own('completePatch');
      geometry();
    }
    own(kind === 'step' ? 'finish' : kind);
    encoder.copyBufferToBuffer(
      g.work,
      g.forceStopOffset * 4,
      this.readback,
      n * 48 + passes * 8,
      8
    );
    encoder.copyBufferToBuffer(g.sites, 0, this.readback, 0, n * 16);
    encoder.copyBufferToBuffer(g.moments, 0, this.readback, n * 16, n * 16);
    encoder.copyBufferToBuffer(this.dynamics, 0, this.readback, n * 32, n * 16);
    d.queue.submit([encoder.finish()]);
    const problem = d.popErrorScope();
    await this.readback.mapAsync(GPUMapMode.READ);
    const copy = this.readback.getMappedRange().slice(0, n * 48 + passes * 8 + 8);
    this.readback.unmap();
    const error = await problem;
    if (error) throw Error(error.message);
    this.work.submissions++;
    const completed = new Float32Array(copy, n * 48 + passes * 8, 2)[1],
      actual = completed - this.completedGeometry;
    this.work.geometryPasses += actual;
    this.work.skippedGeometry = (this.work.skippedGeometry ?? 0) + passes - actual;
    this.completedGeometry = completed;
    const flags = new Uint32Array(copy, n * 48, passes * 2);
    if (flags.some((x) => x !== 0))
      throw Error('Mixing geometry exceeded its certified capacity');
    this.sites = new Float32Array(copy, 0, n * 4);
    this.moments = new Float32Array(copy, n * 16, n * 4);
    this.state = new Float32Array(copy, n * 32, n * 4);
    let r2 = 0,
      max = 0,
      capacity = 0,
      energy = 0,
      kinetic = 0;
    const ridge = p.target / p.kappa;
    for (let i = 0; i < n; i++) {
      const mass = this.moments[4 * i],
        w = this.sites[4 * i + 2],
        r = (p.target - mass - ridge * w) / p.target;
      r2 += r * r;
      max = Math.max(max, Math.abs(r));
      capacity += (mass / p.target - 1) ** 2;
      energy += this.moments[4 * i + 3] + w * (p.target - mass) - 0.5 * ridge * w * w;
      kinetic += this.state[4 * i] ** 2 + this.state[4 * i + 1] ** 2;
    }
    this.diagnostics = {
      energy: energy * p.scale,
      energyGap: ((0.5 * p.target * p.target) / ridge) * r2 * p.scale,
      residualRms: Math.sqrt(r2 / n),
      residualMax: max,
      capacityRms: Math.sqrt(capacity / n),
      kineticTemperature: kinetic / (2 * n),
    };
    if (!Object.values(this.diagnostics).every(Number.isFinite))
      throw Error('Non-finite mixing state');
    if (this.driven) {
      // These cells precede the last move. Their dual value and residual
      // are not measurements of the returned configuration.
      this.diagnostics = {
        driven: true,
        capacityRms: this.diagnostics.capacityRms,
        kineticTemperature: this.diagnostics.kineticTemperature,
      };
      g.cachedGeometryValid = false;
    }
  }
  async force(kind) {
    this.driven = !!(
      this.liveTransport &&
      this.sourceMemory &&
      kind === 'step' &&
      this.engine.activeCount > 2 &&
      (this.substeps ?? 1) === 1
    );
    this.gpu.device.queue.writeBuffer(
      this.control,
      0,
      Float32Array.of(
        0,
        1, // Full weight step before the first merit comparison.
        0,
        0,
        0,
        // 0 cold start, -1 centroid predictor, 1 secant. Inner recovery
        // sets this slot to 2 after the position update.
        // On a source jump, -2 and -3 use local drag and cold weights.
        // Only -3 enables the frozen-partition live update.
        this.sourceMemory && kind === 'step'
          ? this.driven
            ? -3
            : -2
          : this.hasWeightHistory
            ? 1
            : this.ready && !this.engine.densityChange
              ? -1
              : 0,
        tolerance.rms,
        tolerance.max
      )
    );
    await this.solve(kind);
    this.sourceMemory = null;
    this.hasWeightHistory = kind === 'step' && !(this.engine.densityChange > 0);
    if (this.driven) return;
    for (const rounds of [8, 12, 12, 12]) {
      if (
        this.diagnostics.residualRms <= tolerance.rms &&
        this.diagnostics.residualMax <= tolerance.max
      )
        break;
      this.work.extraForceBatches++;
      // The preceding batch ended with certified geometry at these exact sites.
      // Continuing the weight solve changes neither density nor coordinates.
      await this.solve(kind === 'refresh' ? 'refresh' : 'repair', rounds, 1, true);
    }
    if (
      this.diagnostics.residualRms > tolerance.rms ||
      this.diagnostics.residualMax > tolerance.max
    ) {
      this.work.forceRepairs++;
      await this.repairWeights(kind !== 'refresh');
      this.hasWeightHistory = false;
    }
    if (
      this.diagnostics.residualRms > tolerance.rms ||
      this.diagnostics.residualMax > tolerance.max
    )
      throw Error(
        'Mixing force did not converge: ' +
          JSON.stringify({
            kind,
            step: this.step,
            n: this.engine.activeCount,
            ...this.diagnostics,
          })
      );
  }
  async repairWeights(kick) {
    const g = this.gpu,
      d = g.device,
      e = this.engine,
      n = e.activeCount,
      p = this.parameters,
      ridge = p.target / p.kappa;
    const points = Float32Array.from(
      { length: n * 2 },
      (_, i) => this.sites[4 * (i >> 1) + (i % 2)]
    );
    let weights = Float32Array.from({ length: n }, (_, i) => this.sites[4 * i + 2]),
      moments = this.moments;
    const summarize = (w, raw) => {
      let dual = 0,
        r2 = 0,
        max = 0;
      for (let i = 0; i < n; i++) {
        const r = (p.target - raw[4 * i] - ridge * w[i]) / p.target;
        r2 += r * r;
        max = Math.max(max, Math.abs(r));
        dual += raw[4 * i + 3] + w[i] * (p.target - raw[4 * i]) - 0.5 * ridge * w[i] * w[i];
      }
      return {
        energy: dual * p.scale,
        residualRms: Math.sqrt(r2 / n),
        residualMax: max,
        energyGap: ((0.5 * p.target * p.target) / ridge) * r2 * p.scale,
      };
    };
    let stats = summarize(weights, moments);
    for (
      let iteration = 0;
      iteration < 40 && (stats.residualRms > tolerance.rms || stats.residualMax > tolerance.max);
      iteration++
    ) {
      const residual = Float64Array.from(
        weights,
        (w, i) => p.target - moments[4 * i] - ridge * w
      );
      const constant = residual.reduce((a, b) => a + b, 0) / (n * ridge);
      const linear = await g.newtonDirection(p.target, ridge);
      const { direction } = linear;
      this.work.submissions += Math.ceil(g.linearIterations / 16) + 1;
      for (let i = 0; i < n; i++) direction[i] += constant;
      let accepted = false,
        lastSlope;
      // PCG may lose a useful ascent direction on nearly singular, float32
      // cell graphs. A diagonal-scaled true residual remains an ascent
      // direction for the same concave dual. It never alters particle paths.
      for (let fallback = 0; fallback < 2 && !accepted; fallback++) {
        const proposal = fallback
          ? Float64Array.from(residual, (r, i) => r / Math.max(ridge, ridge + linear.diagonal[i]))
          : direction;
        const slope = proposal.reduce((sum, x, i) => sum + x * residual[i], 0) * p.scale;
        lastSlope = slope;
        if (!(slope > 0) || !Number.isFinite(slope)) continue;
        if (fallback) this.work.gradientFallbacks = (this.work.gradientFallbacks ?? 0) + 1;
        for (let a = 1; a > 1e-7; a *= 0.5) {
          const nextWeights = Float32Array.from(weights, (w, i) => w + a * proposal[i]);
          let next;
          try {
            next = await g.measure(points, nextWeights, null, { target: p.target });
          } catch (error) {
            if (error instanceof GeometryOverflowError) continue;
            throw error;
          }
          this.work.submissions++;
          this.work.geometryPasses++;
          const candidate = summarize(nextWeights, next);
          const energyAccepted =
            candidate.energy >=
            stats.energy + 1e-4 * a * slope - 1e-7 * Math.max(1, Math.abs(stats.energy));
          const residualAccepted =
            candidate.residualRms < 0.95 * stats.residualRms &&
            candidate.energy >= stats.energy - 1e-6 * Math.max(1, Math.abs(stats.energy));
          if (energyAccepted || residualAccepted) {
            if (!energyAccepted) this.work.residualAccepts = (this.work.residualAccepts ?? 0) + 1;
            weights = nextWeights;
            moments = next;
            stats = candidate;
            accepted = true;
            break;
          }
        }
      }
      if (!accepted)
        throw Error(
          'Mixing weight line search stalled: ' +
            JSON.stringify({ n, iteration, slope: lastSlope, ...stats })
        );
    }
    if (stats.residualRms > tolerance.rms || stats.residualMax > tolerance.max)
      throw Error('Mixing weight repair did not converge: ' + JSON.stringify(stats));
    for (let i = 0; i < n; i++) {
      this.sites[4 * i + 2] = weights[i];
      for (let axis = 0; axis < 2; axis++) {
        const force = -2 * p.scale * moments[4 * i + 1 + axis] * Math.sqrt(e.width * e.height),
          old = this.state[4 * i + 2 + axis];
        if (kick) this.state[4 * i + axis] += 0.5 * p.h * (old - force);
        this.state[4 * i + 2 + axis] = force;
      }
    }
    this.moments = moments;
    d.queue.writeBuffer(this.dynamics, 0, this.state);
    let capacity = 0,
      kinetic = 0;
    for (let i = 0; i < n; i++) {
      capacity += (moments[4 * i] / p.target - 1) ** 2;
      kinetic += this.state[4 * i] ** 2 + this.state[4 * i + 1] ** 2;
    }
    Object.assign(this.diagnostics, stats, {
      capacityRms: Math.sqrt(capacity / n),
      kineticTemperature: kinetic / (2 * n),
    });
  }
  destroy() {
    this.gpu.destroy();
  }
}
