import { orientationColors } from './print/orientation.js';
import { dotTriangulation, voronoiSegments } from './print/voronoi.js';
import { StippleEngine } from './geometry/engine.js';
import { ContinuousEngine } from './geometry/quality.js';
import { ImageTransport } from './transport/image-transport.js';
import { EscortedBAOAB } from './mixing/escorted-baoab.js';
let engine,
  gpu,
  gpuReason = '',
  generation = 0,
  work = Promise.resolve();
let cachedInput = null,
  cachedInputVersion = null;
async function handle(data) {
  try {
    if (data.type === 'orientation') {
      const diagram = dotTriangulation(new Float32Array(data.dots), data.width, data.height);
      const rgb = orientationColors(diagram, data.light);
      self.postMessage({ type: 'orientation', colors: rgb.buffer }, [rgb.buffer]);
      return;
    }
    if (data.type === 'reset') {
      cachedInput = null;
      cachedInputVersion = null;
      gpu?.destroy();
      gpu = null;
      gpuReason = '';
      const previous = data.preserve ? engine : null;
      const Engine = data.mode === 'lloyd' ? StippleEngine : ContinuousEngine;
      engine = new Engine(data.width || 256, data.height || 192, data.count, data.seed);
      generation = data.generation;
      if (previous) engine.inherit(previous);
      if (data.mode !== 'lloyd') {
        const Solver = data.mode === 'mixing' ? EscortedBAOAB : ImageTransport;
        try {
          gpu = await Solver.create(engine);
        } catch (error) {
          gpuReason = error.message;
        }
      }
      self.postMessage({ type: 'ready', generation, gpuAvailable: !!gpu, gpuReason });
      return;
    }
    if (data.type !== 'frame' || data.generation !== generation) return;
    const start = performance.now();
    let dots,
      backend = data.settings.mode !== 'lloyd' && gpu ? 'WebGPU' : 'CPU';
    let gray;
    if (data.gray) {
      gray = new Float32Array(data.gray);
      if (data.cacheInput) {
        cachedInput = gray.slice();
        cachedInputVersion = data.inputVersion;
      } else {
        cachedInput = null;
        cachedInputVersion = null;
      }
    } else {
      if (!cachedInput || cachedInputVersion !== data.inputVersion)
        throw Error('Missing cached source image');
      gray = cachedInput;
    }
    if (backend === 'WebGPU') {
      try {
        dots = await gpu.process(gray, data.settings);
      } catch (error) {
        if (data.settings.mode === 'mixing') throw error;
        gpuReason = error.message;
        gpu.destroy();
        gpu = null;
        backend = 'CPU';
        dots = engine.process(gray, { ...data.settings, mode: 'lloyd' });
      }
    } else dots = engine.process(gray, { ...data.settings, mode: 'lloyd' });
    const solveMs = performance.now() - start;
    const diagram =
      data.voronoi && dots.length ? dotTriangulation(dots, engine.width, engine.height) : null;
    const mesh = data.voronoi
      ? voronoiSegments(dots, engine.width, engine.height, diagram)
      : null;
    const colors = diagram && data.orientation ? orientationColors(diagram, data.light) : null;
    const ids = data.trackIds ? engine.ids.slice(0, dots.length / 3) : null;
    const recycle = !!data.gray && data.recycleGray;
    const transfer = [dots.buffer];
    if (mesh) transfer.push(mesh.buffer);
    if (colors) transfer.push(colors.buffer);
    if (recycle) transfer.push(gray.buffer);
    if (ids) transfer.push(ids.buffer);
    self.postMessage(
      {
        type: 'frame',
        generation,
        ...(colors ? { colors: colors.buffer } : {}),
        ...(mesh ? { voronoi: mesh.buffer, voronoiMs: performance.now() - start - solveMs } : {}),
        capturedAt: data.capturedAt,
        ...(ids ? { ids: ids.buffer } : {}),
        backend,
        gpuAvailable: !!gpu,
        gpuReason,
        dots: dots.buffer,
        radius: engine.fixedRadius / engine.width,
        metrics: engine.metrics,
        ms: performance.now() - start,
        ...(recycle ? { gray: gray.buffer } : {}),
      },
      transfer
    );
  } catch (error) {
    self.postMessage({ type: 'error', generation: data.generation, message: error.message });
  }
}
// GPU awaits must not let a reset mutate the engine underneath an in-flight frame.
self.onmessage = ({ data }) => {
  work = work.then(() => handle(data));
};
