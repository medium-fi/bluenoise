import { register } from './registration.js';
import { pressure, grainLevel } from './pressure.js';
import { transport } from './ink.js';

// Each 8 x 8 workgroup has 64 landing slots. Leave headroom for dot
// convergence and resample extremes of the studio's detail/budget sliders.
export function workingSize(w, h, count) {
  const ratio = h / w;
  const min = Math.ceil(Math.sqrt((64 * count) / (23 * ratio)) / 32) * 32;
  const max = Math.max(min, Math.floor(Math.sqrt((64 * count) / (1.6 * ratio)) / 32) * 32);
  const width = Math.max(min, Math.min(max, 8 * Math.round(w / 8)));
  return [width, Math.max(8, 8 * Math.round((width * ratio) / 8))];
}

function scaleShader(sw, sh, w, h) {
  return `
  @group(0) @binding(0) var<storage,read> image:array<f32>;
  @group(0) @binding(1) var<storage,read_write> stack:array<f32>;
  @compute @workgroup_size(8,8) fn resize(@builtin(global_invocation_id) id:vec3u){
    if(id.x>=${w}u||id.y>=${h}u){return;}
    let src=vec2f(${sw},${sh});let dst=vec2f(${w},${h});
    let a=vec2f(id.xy)*src/dst;let end=min(src,vec2f(id.xy+1u)*src/dst);
    var total=0.;
    for(var y=u32(a.y);f32(y)<end.y;y++){
      for(var x=u32(a.x);f32(x)<end.x;x++){
        let b=vec2f(f32(x),f32(y));
        let d=min(b+1.,end)-max(b,a);
        total+=d.x*d.y*image[y*${sw}u+x];
      }
    }
    stack[id.y*${w}u+id.x]=total/((end.x-a.x)*(end.y-a.y));
  }`;
}
async function compile(device, source, bindings, kernels) {
  const module = device.createShaderModule({ code: source });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === 'error');
  if (errors.length) throw Error(errors.map((m) => m.lineNum + ' ' + m.message).join('\n'));
  const compiled = await Promise.all(
    kernels.map(async ([entryPoint, x, y, indices]) => {
      const pipeline = await device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module, entryPoint },
      });
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: indices.map((binding) => ({ binding, resource: { buffer: bindings[binding] } })),
      });
      return (pass) => {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(x, y);
      };
    })
  );
  return Object.fromEntries(kernels.map(([name], i) => [name, compiled[i]]));
}

// Only the first live iteration displaces the field. Refine the same
// population in place before committing any positions or mass feedback.
export function transportPasses(k, live) {
  const passes = [k.raster, k.advect, k.vote, k.prefix, k.populate, k.integrate];
  if (live) passes.push(k.predict, k.integrate);
  return [...passes, k.correct, k.separate, k.rebalance, k.finish];
}

// The standard print uses this single field for both playback and stills.
// The only source input is the same toned gray array as the CPU fallback.
export class ImageTransport {
  static async create(engine) {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw Error('WebGPU is unavailable');
    const d = await adapter.requestDevice();
    try {
      const instance = new ImageTransport();
      await instance.init(d, engine);
      return instance;
    } catch (e) {
      d.destroy();
      throw e;
    }
  }
  async init(d, engine) {
    this.device = d;
    this.engine = engine;
    const { width: sw, height: sh, count } = engine;
    const [w, h] = workingSize(sw, sh, count);
    const cols = Math.ceil(w / 8),
      rows = Math.ceil(h / 8),
      tiles = cols * rows;
    const cap = 128 * Math.ceil((tiles * (Math.ceil((64 * count) / (w * h)) + 2)) / 128);
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const buf = (size, usage = storage) => d.createBuffer({ size, usage });
    const headers = 16 + cap * 24;
    const args = (this.args = buf(48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST));
    const before = buf(4 * w * h),
      after = buf(4 * w * h);
    Object.assign(this, { before, after });
    const tally = buf((515 + tiles) * 4);
    const motion = (this.motion = await pressure(d, w, h, before, after, buf, tally, count));
    const pixels = buf(4 * w * h),
      bins = buf(288 * tiles),
      field = buf(headers),
      landed = buf(24 * cap),
      seeds = buf(headers),
      moments = buf(12 * cap),
      out = buf(16 * (count + 1));
    const mapped = buf(out.size, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const input = sw === w && sh === h ? after : buf(4 * sw * sh);
    Object.assign(this, {
      w,
      h,
      cols,
      rows,
      bins,
      field,
      input,
      seeds,
      moments,
      tally,
      out,
      mapped,
    });
    this.params = new Uint32Array([w, h, cols, rows, 0, 0, 0, engine.seed, 0, 0, 0, count]);
    this.floats = new Float32Array(this.params.buffer);
    this.floats[4] = count / (w * h);
    this.frame = 0;
    if (input !== after) {
      const { resize } = await compile(
        d,
        scaleShader(sw, sh, w, h),
        [input, after],
        [['resize', cols, rows, [0, 1]]]
      );
      this.resize = resize;
    }
    const kernels = await compile(
      d,
      transport,
      [args, before, after, pixels, bins, field, landed, seeds, moments, tally, out, motion.flow],
      [
        ['raster', cols, rows, [0, 1, 2, 3, 4, 9]],
        ['advect', cap / 128, 1, [0, 3, 4, 5, 6, 9, 11]],
        ['vote', Math.ceil(tiles / 128), 1, [0, 4, 9, 11]],
        ['prefix', 1, 1, [9]],
        ['populate', cols, rows, [0, 3, 4, 5, 6, 7, 9]],
        ['integrate', cols, rows, [0, 3, 4, 7, 8]],
        ['predict', cap / 128, 1, [0, 3, 7, 8, 9]],
        ['correct', cap / 128, 1, [0, 3, 5, 6, 7, 8, 9, 10]],
        ['separate', cap / 128, 1, [0, 3, 4, 5, 6, 7, 9, 10]],
        ['rebalance', cap / 128, 1, [0, 3, 4, 5, 6, 7, 9, 10]],
        ['finish', cap / 128, 1, [0, 3, 4, 5, 6, 7, 9, 10]],
      ]
    );
    this.kernels = transportPasses(kernels, false);
    this.liveKernels = transportPasses(kernels, true);
    if (engine.activeCount) {
      const u = new Uint32Array(4 + 6 * engine.activeCount),
        f = new Float32Array(u.buffer);
      u[0] = engine.activeCount;
      u[1] = engine.nextId - 1;
      for (let i = 0; i < u[0]; i++) {
        f[4 + i * 6] = (engine.points[2 * i] * w) / sw;
        f[5 + i * 6] = (engine.points[2 * i + 1] * h) / sh;
        u[7 + i * 6] = engine.ids[i];
      }
      d.queue.writeBuffer(field, 0, u);
    }
  }
  async process(gray, settings = {}) {
    const { device: d, motion: m, engine: e, params: p, floats: f } = this;
    const { ink = 1, cycles = 2, frozen = false, polish = true, inputVersion } = settings;
    const fresh = !this.frame || inputVersion === undefined || this.lastVersion !== inputVersion;
    // Re-rendered stills can differ by a fraction of a single pixel of
    // total ink. Compare against the last solved frame, so changes accumulate.
    let repeat =
      fresh &&
      !frozen &&
      this.frame >= 16 &&
      this.reference &&
      this.ink === ink &&
      this.cycles === cycles &&
      !this.finished;
    if (repeat) {
      let difference = 0;
      for (let i = 0; i < gray.length; i++) {
        difference += Math.abs(gray[i] - this.reference[i]);
        if (difference > 0.5) {
          repeat = false;
          break;
        }
      }
    }
    const keep =
      repeat ||
      (!fresh &&
        frozen &&
        this.finished &&
        ink === this.ink &&
        polish === this.polish &&
        cycles === this.cycles);
    if (keep) {
      this.rested = true;
      const dots = new Float32Array(3 * e.activeCount);
      for (let i = 0; i < e.activeCount; i++) {
        dots[i * 3] = e.points[2 * i] / e.width;
        dots[i * 3 + 1] = e.points[2 * i + 1] / e.height;
        dots[i * 3 + 2] = e.fixedRadius / e.width;
      }
      return dots;
    }
    this.finished = frozen;
    this.polish = polish;
    this.cycles = cycles;
    const follow = fresh && this.frame > 0;
    let grain = 0;
    const encoder = d.createCommandEncoder();
    if (fresh) {
      d.queue.writeBuffer(this.input, 0, gray);
      if (this.resize) {
        const pass = encoder.beginComputePass();
        this.resize(pass);
        pass.end();
      }
      if (follow) {
        const [x, y, noise, rigid] = register(this.reference, gray, e.width, e.height);
        grain = grainLevel(noise);
        m.encode(
          encoder,
          this.ink,
          ink,
          (x * this.w) / e.width,
          (y * this.h) / e.height,
          noise,
          rigid ? 1 : 0,
          false,
          this.rested
        );
        this.rested = false;
      }
      this.reference ??= new Float32Array(gray.length);
      this.reference.set(gray);
    }
    this.lastVersion = inputVersion;
    // Multiple iterations use the same density. Apply image motion exactly
    // once, then relax only the residual error of the transported field.
    const rounds = frozen ? (polish ? 12 + 4 * cycles : 4 + 2 * cycles) : Math.max(1, cycles - 1);
    const values = new Uint32Array(rounds * p.length);
    for (let i = 0; i < rounds; i++) {
      p[5] = this.frame++;
      f[8] = ink;
      f[9] = frozen ? 0.48 : cycles === 1 ? 0.26 : 0.35;
      // 0 relax only, 1 live, 2 new exposure or held input, 3 held residual.
      p[10] =
        i === 0 && follow
          ? frozen || this.ink !== ink
            ? 2
            : 1
          : frozen && i > 0 && i % 4 === 1
            ? 3
            : 0;
      f[6] = p[10] === 1 ? grain : 0;
      values.set(p, i * p.length);
    }
    this.ink = ink;
    if (!this.snapshots)
      this.snapshots = d.createBuffer({
        size: 48 * 32,
        usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
    d.queue.writeBuffer(this.snapshots, 0, values);
    for (let i = 0; i < rounds; i++) {
      encoder.copyBufferToBuffer(this.snapshots, 48 * i, this.args, 0, 48);
      if (values[p.length * i + 10] === 3) m.encode(encoder, ink, ink, 0, 0, 0, 0, true);
      encoder.clearBuffer(this.bins);
      encoder.clearBuffer(this.tally);
      encoder.clearBuffer(this.moments);
      encoder.clearBuffer(this.seeds, 0, 16);
      encoder.clearBuffer(this.field, 8, 8);
      const pass = encoder.beginComputePass();
      const live = values[p.length * i + 10] === 1 && values[p.length * i + 5] >= 6;
      for (const run of live ? this.liveKernels : this.kernels) run(pass);
      pass.end();
    }
    if (fresh) {
      encoder.copyBufferToBuffer(this.after, 0, this.before, 0, this.before.size);
    }
    encoder.copyBufferToBuffer(this.out, 0, this.mapped, 0, this.out.size);
    d.queue.submit([encoder.finish()]);
    await this.mapped.mapAsync(GPUMapMode.READ);
    try {
      const buffer = this.mapped.getMappedRange(),
        u = new Uint32Array(buffer),
        v = new Float32Array(buffer);
      const n = u[0];
      if (u[3] !== 0x1ced || n > e.count) throw Error('Invalid field readback');
      const dots = new Float32Array(3 * n);
      let sum = 0;
      for (let i = 0; i < n; i++) {
        const k = 4 * i + 4,
          x = v[k] / this.w,
          y = v[k + 1] / this.h;
        e.ids[i] = u[k + 2];
        e.points[2 * i] = x * e.width;
        e.points[2 * i + 1] = y * e.height;
        // Use exactly the same float32 round trip as a repeated frame.
        dots[3 * i] = e.points[2 * i] / e.width;
        dots[3 * i + 1] = e.points[2 * i + 1] / e.height;
        dots[3 * i + 2] = e.fixedRadius / e.width;
        sum += v[k + 3] ** 2;
      }
      e.activeCount = n;
      e.nextId = u[2] + 1;
      e.frame++;
      e.metrics = {
        capacityRms: n ? Math.sqrt(sum / n) : 0,
        analytic: false,
        overflow: u[1],
        phase: frozen ? 'frozen' : 'live',
        settled: frozen,
        rounds,
      };
      return dots;
    } finally {
      this.mapped.unmap();
    }
  }
  destroy() {
    this.device.destroy();
  }
}
