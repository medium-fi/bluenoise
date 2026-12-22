import { cellShader } from './shaders/cells.js';

export class GeometryOverflowError extends Error {
  constructor(stage, count, reason) {
    super(
      `${stage} geometry overflow (${count}, reason ${reason}); no approximate result accepted.`
    );
    this.name = 'GeometryOverflowError';
    this.count = count;
    this.reason = reason;
  }
}

export class AnalyticGPU {
  static async create(width, height, count) {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('WebGPU unavailable');
    const device = await adapter.requestDevice();
    const gpu = new AnalyticGPU(device, width, height, count);
    try {
      await gpu.initialize();
      return gpu;
    } catch (e) {
      gpu.destroy();
      throw e;
    }
  }
  constructor(device, width, height, count) {
    this.device = device;
    this.width = width;
    this.height = height;
    this.densitySide = 2 ** Math.ceil(Math.log2(Math.ceil(width / 4)));
    this.buffers = [];
    this.neighborCapacity = 64;
    this.setCount(count);
  }
  setCount(count) {
    if (count !== this.count) {
      this.cachedGeometryValid = false;
    }
    this.count = count;
    this.side = 2 ** Math.ceil(Math.log2(Math.max(1, Math.sqrt(count / 4))));
    this.nodes = (4 * this.side * this.side - 1) / 3;
  }
  buffer(size, usage) {
    const b = this.device.createBuffer({ size: Math.max(4, size), usage });
    this.buffers.push(b);
    return b;
  }
  async initialize() {
    const d = this.device,
      n = this.count,
      S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.params = this.buffer(48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    this.sites = this.buffer(n * 16, S);
    this.density = this.buffer(
      this.width * this.height * 16 + 6 * this.densitySide * this.height * 4,
      S
    );
    this.tree = this.buffer((this.nodes + this.side * this.side + n + 4) * 4, S);
    this.moments = this.buffer(n * 16, S);
    this.edges = this.buffer(n * this.neighborCapacity * 8, S);
    this.forceStopOffset = n * 8 + this.nodes * 3;
    this.work = this.buffer((this.forceStopOffset + n + 3) * 4, S);
    this.partials = this.buffer(Math.ceil(n / 64) * 16, S);
    this.state = this.buffer(64, S);
    this.readback = this.buffer(n * 32 + 16, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);

    const densityLevels = Array.from(
      { length: Math.log2(this.densitySide) },
      (_, i) => 2 ** (i + 1)
    );
    const compile = async (fast) => {
      const code = cellShader(this, densityLevels, fast);
      const module = d.createShaderModule({ code });
      const { messages } = await module.getCompilationInfo();
      const errors = messages.filter((message) => message.type === 'error');
      if (errors.length) throw Error(errors.map((m) => `${m.lineNum}: ${m.message}`).join('\n'));
      return module;
    };
    const [module, fastModule] = await Promise.all([compile(false), compile(true)]);
    const layout = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        ...[1, 2, 3, 4, 5, 6, 7, 8].map((binding) => ({
          binding,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'storage' },
        })),
      ],
    });
    const pipelineLayout = d.createPipelineLayout({ bindGroupLayouts: [layout] });
    this.pipelines = {};
    const pipeline = (module, entryPoint) =>
      d.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint } });
    for (const entryPoint of [
      ...densityLevels.map((span) => `densityUp${span}`),
      'timeA',
      'timeB',
      'timePropose',
      'timeCommit',
      'streamInit',
      'prefix',
      'clear',
      'build',
      'initializeSoftCG',
      'coarseLeaf',
      'up2',
      'up4',
      'up8',
      'up16',
      'up32',
      'up64',
      'up128',
      'precondition',
      'multiply',
      'reduceCG',
      'finishCG',
      'advanceCG',
      'reduceNext',
      'finishNext',
      'centerInitial',
      'directionCG',
    ])
      this.pipelines[entryPoint] = await pipeline(module, entryPoint);

    this.pipelines.integrateFallback = await pipeline(module, 'integrate');
    this.pipelines.integrate = await pipeline(fastModule, 'integrate');
    this.group = d.createBindGroup({
      layout,
      entries: [
        this.params,
        this.sites,
        this.density,
        this.tree,
        this.moments,
        this.edges,
        this.work,
        this.partials,
        this.state,
      ].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
  }
  setParams(target, step = 1, ridge = 1e-5, linearTolerance = 1e-5) {
    const raw = new ArrayBuffer(48);
    new Uint32Array(raw).set([
      this.width,
      this.height,
      this.count,
      this.side,
      this.nodes,
      (this.side * this.side - 1) / 3,
      Math.ceil(this.count / 64),
      this.streaming ? 2 : 0,
    ]);
    new Float32Array(raw).set([target, step, ridge, linearTolerance ** 2], 8);
    this.device.queue.writeBuffer(this.params, 0, raw);
  }
  upload(points, weights, density, memory = null) {
    this.cachedGeometryValid = false;
    const a = new Float32Array(this.count * 4);
    for (let i = 0; i < this.count; i++) {
      a[4 * i] = points[2 * i];
      a[4 * i + 1] = points[2 * i + 1];
      a[4 * i + 2] = weights[i];
      if (memory) a[4 * i + 3] = memory[i];
    }
    this.device.queue.writeBuffer(this.sites, 0, a);
    if (density) {
      this.device.queue.writeBuffer(
        this.density,
        0,
        density instanceof Float32Array ? density : Float32Array.from(density)
      );
      this.prefixDirty = true;
    }
  }
  dispatch(pass, name, count = this.count) {
    if (name === 'timeCommit') {
      this.cachedGeometryValid = false;
    }
    pass.setPipeline(this.pipelines[name]);
    pass.dispatchWorkgroups(name.startsWith('finish') ? 1 : Math.ceil(count / 64));
  }
  geometry(pass) {
    if (!this.inForce)
      this.device.queue.writeBuffer(this.work, this.forceStopOffset * 4, Float32Array.of(0));
    if (this.prefixDirty) {
      this.dispatch(pass, 'prefix', Math.ceil(this.width / 4) * this.height);
      const side = this.densitySide;
      for (let span = 2; span <= side; span *= 2)
        this.dispatch(pass, `densityUp${span}`, (this.height * side) / span);
      this.prefixDirty = false;
    }
    this.dispatch(pass, 'clear', Math.max(this.nodes, this.side * this.side));
    this.dispatch(pass, 'build');
    this.dispatch(pass, 'integrate');
    this.dispatch(pass, 'integrateFallback');
    this.cachedGeometryValid = true;
  }
  precondition(pass) {
    this.dispatch(pass, 'coarseLeaf', this.side * this.side);
    for (let level = this.side / 2; level >= 2; level /= 2)
      this.dispatch(pass, `up${level}`, level * level);
    this.dispatch(pass, 'precondition');
  }
  async measure(points, weights, density, { target }) {
    this.setParams(target);
    this.upload(points, weights, density);
    this.device.queue.writeBuffer(this.work, this.forceStopOffset * 4, Float32Array.of(0));
    const d = this.device;
    d.pushErrorScope('validation');
    const encoder = d.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setBindGroup(0, this.group);
    this.geometry(pass);
    pass.end();
    encoder.copyBufferToBuffer(this.moments, 0, this.readback, 0, this.count * 16);
    encoder.copyBufferToBuffer(
      this.tree,
      (this.nodes + this.side * this.side + this.count) * 4,
      this.readback,
      this.count * 16,
      8
    );
    d.queue.submit([encoder.finish()]);
    const error = d.popErrorScope();
    await this.readback.mapAsync(GPUMapMode.READ);
    const raw = this.readback.getMappedRange();
    const values = new Float32Array(raw.slice(0, this.count * 16)),
      flags = new Uint32Array(raw, this.count * 16, 2).slice();
    this.readback.unmap();
    const problem = await error;
    if (problem || flags[0]) {
      this.cachedGeometryValid = false;
    }
    if (problem) throw new Error(problem.message);
    if (flags[0]) throw new GeometryOverflowError('Analytic', flags[0], flags[1]);
    return values;
  }
  // Solve for the soft weights, retaining the diagonal for line search recovery.
  async newtonDirection(target, ridge) {
    const iterations = 64,
      relativeTolerance = 1e-5;
    this.setParams(target, 1, ridge, relativeTolerance);
    const d = this.device;
    this.linearIterations = 0;
    for (let start = 0; start < iterations; start += 16) {
      const encoder = d.createCommandEncoder(),
        pass = encoder.beginComputePass();
      pass.setBindGroup(0, this.group);
      if (start === 0) {
        this.dispatch(pass, 'initializeSoftCG');
        this.precondition(pass);
        for (const name of ['reduceNext', 'finishNext', 'centerInitial'])
          this.dispatch(pass, name);
      }
      const end = Math.min(iterations, start + 16);
      for (let i = start; i < end; i++) {
        for (const name of ['multiply', 'reduceCG', 'finishCG', 'advanceCG'])
          this.dispatch(pass, name);
        this.precondition(pass);
        for (const name of ['reduceNext', 'finishNext', 'directionCG']) this.dispatch(pass, name);
      }
      pass.end();
      encoder.copyBufferToBuffer(this.state, 8, this.readback, 0, 4);
      encoder.copyBufferToBuffer(this.state, 32, this.readback, 4, 4);
      d.queue.submit([encoder.finish()]);
      await this.readback.mapAsync(GPUMapMode.READ, 0, 8);
      const norms = new Float32Array(this.readback.getMappedRange(0, 8));
      const done = norms[0] <= Math.max(1e-18, norms[1] * relativeTolerance ** 2 * 1.01);
      this.readback.unmap();
      this.linearIterations = end;
      if (done) break;
    }
    const bytes = this.count * 8,
      encoder = d.createCommandEncoder();
    encoder.copyBufferToBuffer(this.work, 0, this.readback, 0, this.count * 4);
    encoder.copyBufferToBuffer(
      this.work,
      this.count * 20,
      this.readback,
      this.count * 4,
      this.count * 4
    );
    d.queue.submit([encoder.finish()]);
    await this.readback.mapAsync(GPUMapMode.READ, 0, bytes);
    const copy = this.readback.getMappedRange(0, bytes).slice(0);
    this.readback.unmap();
    const direction = new Float32Array(copy, 0, this.count);
    return { direction, diagonal: new Float32Array(copy, this.count * 4, this.count) };
  }
  destroy() {
    for (const b of this.buffers) b.destroy();
    this.device.destroy();
  }
}
