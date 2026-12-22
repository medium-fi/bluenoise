import { createDotRenderer } from './print/dot-renderer.js';
import { mountPrintControls } from './studio/print-controls.js';
import { fitColorMix, colorMixAt, rgbaToGray } from './studio/color-mix.js';
import { autoToneSteps } from './studio/auto-tone.js';
import { ToneMapper, TONE_KEYS, TONE_DEFAULTS, drawHistogram } from './studio/tone.js';
import { mountPresets } from './studio/preset-controls.js';
import { framing } from './studio/framing.js';
import { mountMedia } from './studio/media.js';
import { mountToolbar } from './studio/toolbar.js';
import { fine, lookKeys, normalizeLook, sourceLooks } from './studio/studio-look.js';
import { orientationWorker } from './studio/orientation-worker.js';
import { OrientationPalette } from './print/orientation.js';
import { DotTimeline } from './print/presentation.js';
import { DotFades } from './print/dot-fades.js';

const { Stage, scenes } = globalThis.BluenoiseScenes;
const $ = (id) => document.getElementById(id);
const timeline = new DotTimeline({ adaptiveCadence: true, maxDurationMs: 120 });
const fades = new DotFades();
let fadePending = false;
function resetPresentation() {
  timeline.reset();
  fades.reset();
  fadePending = false;
}

const query = new URLSearchParams(location.search);
if (location.protocol === 'file:') document.querySelector('.wordmark').href = location.pathname;
const startHot = query.get('mode') === 'hot';
const requested = query.get('scene');
const initial = scenes.find((entry) => entry.id === requested) ?? scenes[0];
let look = { ...fine, hot: startHot };
let gpuAvailable = null;
let refreshPresets;
const canvas = $('output'),
  video = $('video');
const analysis = document.createElement('canvas');
analysis.width = 256;
analysis.height = 192;
const ctx = analysis.getContext('2d', { willReadFrequently: true });
const preview = $('sourcePreview');
preview.width = 256;
preview.height = 192;
const previewCtx = preview.getContext('2d');
let mode = startHot ? 'mixing' : 'transport';
let source = 'demo',
  paused = !!initial.paused,
  ready = false,
  busy = false;
let generation = 0,
  seed = 42,
  time = 0,
  lastTick = 0,
  lastDispatch = 0,
  lastVideoTime = -1,
  lastSceneTime = null,
  cpuPasses = 0,
  lastCompleted = 0,
  fps = 0,
  compute = 0,
  latestDots,
  nominalRadius = 0,
  latestRadius = 0,
  latestVoronoi = null;
let stage,
  currentScene,
  closing = false;
const scenePicker = $('scene');
const quickScene = $('quickScene');
for (const entry of scenes) {
  scenePicker.add(new Option(entry.name, entry.id));
  quickScene.add(new Option(entry.name, entry.id));
}
function syncScenePickers() {
  const demo = source === 'demo';
  scenePicker.value = quickScene.value = demo ? (currentScene?.id ?? '') : '';
  $('sourceName').hidden = demo;
  $('sceneCaption').hidden = !demo;
}
const loading = $('loading');
const progress = $('progress');
function setProgress(percent) {
  progress.setAttribute('aria-valuenow', Math.round(percent));
  progress.style.setProperty('--fraction', percent / 100);
}
function buildProgress(fraction) {
  setProgress(10 + 70 * fraction);
  // Give the browser a turn to paint and handle input between batches.
  return globalThis.scheduler?.yield?.() ?? new Promise((resolve) => setTimeout(resolve, 0));
}
async function loadScene(entry) {
  scenePicker.disabled = quickScene.disabled = true;
  scenePicker.value = quickScene.value = entry.id;
  try {
    setProgress(10);
    stage ??= await Stage.create();
    if (closing) return;
    await stage.set(entry.create, buildProgress);
    if (closing) return;
    setProgress(95);
    currentScene = entry;
    stage.model.setPolarity?.(look.lightMode);
    captureTone.set(entry.captureTone);
    time = 0;
    if (source === 'demo') {
      frame.reset(entry);
      updatePause();
      dirty = true;
    }
  } catch (error) {
    console.error('Scene:', error);
    if (source === 'demo') {
      loading.hidden = true;
      showNotice('Could not load ' + entry.name + '. Try another scene or open a file.');
    }
  } finally {
    if (closing) stage?.dispose();
    else {
      scenePicker.disabled = quickScene.disabled = false;
      syncScenePickers();
    }
  }
}
function chooseScene({ currentTarget }) {
  const entry = scenes.find((e) => e.id === currentTarget.value);
  if (!entry) return;
  const held = source === 'demo' ? paused : !!entry.paused;
  media.useDemo();
  paused = held;
  updatePause();
  if (entry !== currentScene) loadScene(entry);
}
scenePicker.addEventListener('change', chooseScene);
quickScene.addEventListener('change', chooseScene);
let dirty = true;
let pendingFrame = null,
  activePreview = null,
  spareGray = null,
  lastCapture = 0;
let heldGray = null,
  heldToned = null,
  heldRGBA = null;
let inputSequence = 0,
  heldInputVersion = null,
  submittedInputVersion = null;
let colorFit = null;
let histogramAt = -Infinity;
const tone = new ToneMapper();
const captureTone = new ToneMapper();
let autoPending = false,
  autoTicket = 0;
function cancelAutoTone() {
  autoTicket++;
  autoPending = false;
  $('autoTone').disabled = false;
  $('autoTone').textContent = 'Auto';
  $('autoToneStatus').hidden = true;
}
async function startAutoTone(raw) {
  const ticket = autoTicket;
  try {
    const steps = autoToneSteps(raw, { light: look.lightMode, ink: look.ink / 100 });
    // First step copies the raw capture before the worker can take its buffer.
    let step = steps.next();
    while (!step.done) {
      await new Promise((resolve) => setTimeout(resolve, 0));
      if (ticket !== autoTicket) return;
      step = steps.next();
    }
    if (ticket !== autoTicket) return;
    const result = step.value;
    if (result.changed) applyLook({ ...look, ...result.settings });
    cancelAutoTone();
    $('autoToneStatus').textContent =
      result.reason === 'flat'
        ? 'Not enough tonal range to adjust.'
        : result.changed
          ? 'Tone adjusted.'
          : 'No change needed.';
    $('autoToneStatus').hidden = false;
  } catch (error) {
    if (ticket !== autoTicket) return;
    cancelAutoTone();
    showNotice('Auto could not read this source. Try again once the image is ready.');
    console.error('Auto tone:', error);
  }
}
function refreshHistogram(raw) {
  const stats = tone.histogram(raw);
  drawHistogram($('histogram'), tone, look.lightMode);
  $('blackReadout').textContent = 'Black ' + (stats.black * 100).toFixed(1) + '%';
  $('whiteReadout').textContent = 'White ' + (stats.white * 100).toFixed(1) + '%';
  $('histogram').setAttribute(
    'aria-label',
    `Adjusted luminance: ${(stats.black * 100).toFixed(1)} percent near black, ${(stats.white * 100).toFixed(1)} percent near white. Source in gray, adjusted in accent color.`
  );
}
const cpuBudgetLimit = 10000;
const effectiveBudget = () =>
  mode === 'lloyd' ? Math.min(look.count, cpuBudgetLimit) : look.count;
// Both the solver and the color worker run the same module graph.
const workerURL = URL.createObjectURL(new Blob([WORKER_SOURCE], { type: 'text/javascript' }));
const createWorker = () => new Worker(workerURL);
const worker = createWorker();
let latestIds = null;
const orientation = orientationWorker(
  createWorker,
  (ids, colors) => {
    setPalette(ids, colors);
    matchColors();
    if (timeline.receivedAt === null) present();
    requestColors();
  },
  () => {
    applyLook({ ...look, showOrientation: false });
    showNotice('Orientation coloring could not start.');
  }
);

let palette = null,
  previousPalette = null,
  directColors = null,
  trackColors = null;

function resetColors() {
  orientation.reset();
  palette = null;
  previousPalette = null;
  directColors = null;
  trackColors = null;
}
function setPalette(ids, colors) {
  previousPalette = palette;
  palette = new OrientationPalette(ids, new Uint8Array(colors));
}
function matchColors() {
  const neutral = look.lightMode ? 244 : 189;
  directColors = latestIds && palette ? palette.forIds(latestIds, neutral) : null;
  trackColors =
    timeline.count === latestIds?.length
      ? directColors
      : timeline.count && palette
        ? palette.forIds(timeline.current.ids.subarray(0, timeline.count), neutral, previousPalette)
        : null;
}
function requestColors() {
  if (!look.showOrientation || look.showVoronoi || !latestIds?.length) return;
  orientation.request(
    latestDots,
    latestIds,
    analysis,
    look.lightMode,
    holding() && mode !== 'mixing'
  );
}

let render;
try {
  render = createDotRenderer(
    canvas,
    () => latestRadius,
    () => look.lightMode,
    () => Math.min(3200, Math.max(1600, Math.round(4.5 * Math.sqrt(look.count))))
  );
} catch (error) {
  loading.textContent = error.message;
}
canvas.addEventListener('webglcontextlost', (event) => {
  event.preventDefault();
  paused = true;
  showNotice('The graphics context was interrupted. Reload the page to restart.');
});

function present(now = performance.now()) {
  if (!render || !latestDots) return;
  if (fades.receivedAt !== null) {
    render.fades(fades, now);
    fadePending = now < fades.until;
  } else if (timeline.receivedAt !== null) {
    render.tracks(timeline, now, trackColors);
  } else {
    render(latestDots, look.showVoronoi ? latestVoronoi : null, directColors);
  }
}

function reset({ preserve = false, preserveCapture = false } = {}) {
  setPrintReady(false);
  resetColors();
  latestIds = null;
  cancelAutoTone();
  const captured = preserveCapture ? heldGray : null;
  heldRGBA = preserveCapture ? heldRGBA : null;
  resetPresentation();
  latestVoronoi = null;
  heldInputVersion = null;
  submittedInputVersion = null;
  generation++;
  ready = false;
  busy = false;
  activePreview = null;
  pendingFrame = null;
  spareGray = null;
  heldGray = captured;
  heldToned = null;
  histogramAt = -Infinity;
  lastCapture = 0;
  lastDispatch = 0;
  lastVideoTime = -1;
  dirty = true;
  loading.hidden = !!latestDots;
  const width = mode === 'lloyd' ? 256 : look.detailSize;
  // The analysis canvas still holds the raw held frame. Resize that exact
  // capture if the new look asks for a different working resolution.
  if (captured && source !== 'image' && source !== 'demo' && analysis.width !== width) {
    const copy = document.createElement('canvas');
    copy.width = width;
    copy.height = width * 0.75;
    const copyCtx = copy.getContext('2d');
    copyCtx.drawImage(analysis, 0, 0, copy.width, copy.height);
    analysis.width = width;
    analysis.height = copy.height;
    ctx.drawImage(copy, 0, 0);
    heldRGBA = ctx.getImageData(0, 0, width, analysis.height).data;
    heldGray = new Float32Array(width * analysis.height);
    convertColor(heldRGBA, heldGray);
  } else if (analysis.width !== width) {
    analysis.width = width;
    analysis.height = width * 0.75;
    heldGray = null;
    heldRGBA = null;
  }
  worker.postMessage({
    type: 'reset',
    generation,
    width,
    height: analysis.height,
    mode,
    count: effectiveBudget(),
    seed: seed++,
    preserve,
  });
}
worker.onmessage = ({ data }) => {
  if (data.generation !== generation) return;
  if (data.type === 'error') {
    busy = false;
    ready = false;
    pendingFrame = null;
    resetPresentation();
    paused = true;
    updatePause();
    loading.hidden = false;
    loading.textContent = 'Rendering stopped: ' + data.message;
    return;
  }
  if (data.type === 'ready') {
    ready = true;
    gpuAvailable = data.gpuAvailable;
    $('hot').disabled = !gpuAvailable;
    if (!gpuAvailable && mode !== 'lloyd') {
      useCpu();
      return;
    }
    $('gpuStatus').textContent = gpuAvailable
      ? 'WebGPU ready'
      : 'CPU fallback · up to 10,000 dots at 256 × 192';
    $('gpuStatus').title =
      data.gpuReason ||
      'Assignment, reductions, weights, and centroids run on GPU. Includes point readback.';
    return;
  }
  if (!ready) return; // Ignore a late frame after a fatal error until reset.
  busy = false;
  if (data.gray?.byteLength === analysis.width * analysis.height * 4)
    spareGray = new Float32Array(data.gray);
  latestDots = new Float32Array(data.dots);
  setPrintReady(true);
  latestVoronoi = data.voronoi ? new Float32Array(data.voronoi) : null;
  nominalRadius = data.radius;
  latestRadius = (nominalRadius * look.markSize) / 100;
  if (!loading.hidden) {
    setProgress(100);
    loading.hidden = true;
  }
  const now = performance.now();
  activePreview?.record(now - data.capturedAt);
  activePreview = null;
  latestIds = data.ids ? new Uint32Array(data.ids) : null;
  if (data.colors && look.showOrientation && latestIds) setPalette(latestIds, data.colors);
  if (latestIds && interpolate()) {
    timeline.push(latestDots, latestIds, now, data.capturedAt ?? now, generation);
  } else if (latestIds && useFades()) {
    fades.push(latestDots, latestIds, now);
    fadePending = now < fades.until;
  } else resetPresentation();
  if (look.showOrientation) {
    matchColors();
    requestColors();
  }
  if (!fadePending && timeline.receivedAt === null) present(now);
  if (lastCompleted) {
    const gap = now - lastCompleted;
    fps = gap > 180 ? 0 : 1000 / (fps ? (0.85 * 1000) / fps + 0.15 * gap : gap);
  }
  lastCompleted = now;
  compute = compute ? compute * 0.85 + data.ms * 0.15 : data.ms;
  $('fps').textContent = fps.toFixed(0);
  $('ms').textContent = compute.toFixed(1);
  $('dotReadout').textContent = (latestDots.length / 3).toLocaleString();
  const analytic = (mode === 'transport' || mode === 'mixing') && data.metrics.analytic;
  $('capacity').textContent =
    (analytic ? '' : '≈ ') + (data.metrics.capacityRms * 100).toFixed(analytic ? 3 : 1) + '%';
  $('capacity').title = analytic
    ? (data.metrics.measuredBeforeRepair
        ? 'Analytic cell mass before local repairs; live solve is not fully converged. Maximum relative error: '
        : 'Analytically integrated cell mass. Maximum relative error: ') +
      ((data.metrics.maxCapacityError || 0) * 100).toFixed(2) +
      '%'
    : 'Approximate fractional-cell mass estimate, not an analytic capacity measurement.';
  $('backend').textContent = data.backend;
  if (mode === 'mixing' && data.gpuAvailable) {
    const m = data.metrics.mixing;
    $('capacity').title = m.driven
      ? 'Cell mass before the last position correction. The next held frame solves at the new positions.'
      : 'Cell-mass variation includes the soft capacity penalty and thermal motion; it is not the numerical force-solve error.';
    $('gpuStatus').textContent = m.empty ? 'Hot · empty image' : 'Hot · live sampling';
    $('gpuStatus').title = 'Surviving dots carry momentum as the image changes.';
  }
  if (mode === 'transport' && data.gpuAvailable) {
    $('gpuStatus').textContent = data.metrics.settled ? 'Still' : 'Live';
    if (data.metrics.settled) $('fps').textContent = '—';
  }
  if (mode !== 'lloyd' && !data.gpuAvailable) {
    useCpu();
    return;
  }
  dispatchPending();
};
worker.onerror = () => {
  busy = false;
  ready = false;
  loading.hidden = false;
  loading.textContent =
    'The rendering worker could not start. Open this app through localhost (npm run dev).';
};

const sceneReady = () => currentScene && !scenePicker.disabled;
const sceneTime = () => currentScene?.frameTime?.(time) ?? time;
function drawSource(width = analysis.width) {
  if (source === 'demo') {
    if (!sceneReady()) return false;
    try {
      lastSceneTime = sceneTime();
      // Keep the solver's grid fixed as the scene render changes size.
      const image = stage.render(lastSceneTime, width, width * 0.75, frame.view);
      ctx.drawImage(image, 0, 0, analysis.width, analysis.height);
      return true;
    } catch (error) {
      console.error('Scene rendering:', error);
      stage.dispose();
      stage = currentScene = null;
      loading.hidden = true;
      syncScenePickers();
      showNotice('The scene renderer stopped. Camera and Open file are still available.');
      return false;
    }
  }
  return media.draw(ctx, frame.view, source);
}
const frame = framing(canvas, () => {
  dirty = true;
  heldGray = heldRGBA = heldToned = null;
  pendingFrame = null;
  histogramAt = -Infinity;
});
const holding = () => !frame.moving && (paused || source === 'image');
const interpolate = () => mode === 'mixing' && look.smoothMixing && !look.showVoronoi;
const useFades = () =>
  mode !== 'mixing' && !look.showVoronoi && !look.showOrientation && !holding();
function submitFrame(gray, capturedAt, inputVersion, cacheInput = false) {
  const dt = lastDispatch ? capturedAt - lastDispatch : 33;
  lastDispatch = capturedAt;
  busy = true;
  if (mode === 'lloyd' && holding()) cpuPasses++;
  submittedInputVersion = cacheInput ? inputVersion : null;
  worker.postMessage(
    {
      type: 'frame',
      generation,
      capturedAt,
      inputVersion,
      cacheInput,
      trackIds: useFades() || interpolate() || look.showOrientation,
      orientation: look.showOrientation,
      light: look.lightMode,
      voronoi: look.showVoronoi,
      ...(gray ? { gray: gray.buffer } : {}),
      recycleGray: !!gray,
      settings: {
        mode,
        inputVersion,
        mixing: { temperature: look.mixingAmount * 0.000075, friction: look.mixingFriction },
        ink: look.ink / 100,
        cycles: look.rounds,
        frozen: holding(),
        polish: look.blueNoise && holding(),
        dt,
      },
    },
    gray ? [gray.buffer] : []
  );
}
function queueFrame(gray, capturedAt, inputVersion, cacheInput) {
  pendingFrame = { gray, capturedAt, inputVersion, cacheInput, generation };
  dispatchPending();
}
function dispatchPending() {
  if (!ready || busy || document.hidden || !pendingFrame) return;
  const frame = pendingFrame;
  pendingFrame = null;
  if (frame.generation === generation)
    submitFrame(frame.gray, frame.capturedAt, frame.inputVersion, frame.cacheInput);
}
function tick(now) {
  requestAnimationFrame(tick);
  const delta = lastTick ? Math.min(100, now - lastTick) : 16;
  lastTick = now;
  if (document.hidden || !render) return;
  frame.advance(now, delta);
  if (fadePending || timeline.receivedAt !== null) present(performance.now());
  if (!paused && source === 'demo' && sceneReady()) {
    const rate = currentScene.playbackRate?.(frame.view[2]) ?? 1;
    time += (rate * delta) / 1000;
  }
  // One solve in flight; the capture pipeline keeps only the newest pending input.
  if (!ready || now - lastCapture < (mode === 'lloyd' ? 30 : 14)) return;
  if (
    mode !== 'mixing' &&
    !paused &&
    !dirty &&
    source !== 'demo' &&
    source !== 'image' &&
    media.frameNumber() === lastVideoTime
  )
    return;
  if (
    source === 'demo' &&
    !paused &&
    !dirty &&
    mode === 'transport' &&
    currentScene?.frameTime &&
    sceneTime() === lastSceneTime
  )
    return;
  const held = holding();
  if (dirty || !held) cpuPasses = 0;
  if (held && mode === 'lloyd' && cpuPasses >= 24 && !autoPending) return;
  // A held print gets its refinement in one worker job. Never keep
  // perturbing a finished field just because the monitor refreshed.
  if (held && mode === 'transport' && heldToned && !dirty && !autoPending) {
    if (histogramVisible() && histogramAt === -Infinity) {
      refreshHistogram(heldGray);
      histogramAt = now;
    }
    return;
  }
  const cacheInput = mode !== 'lloyd' && held;
  if (cacheInput && heldToned && submittedInputVersion === heldInputVersion && !autoPending) {
    if (histogramVisible() && now - histogramAt >= 125) {
      refreshHistogram(heldGray);
      histogramAt = now;
    }
    lastCapture = now;
    dirty = false;
    queueFrame(null, now, heldInputVersion, true);
    return;
  }
  // A ray march and a solve contend for the same GPU. Wait for the last
  // solve before capturing the newest view and time the whole round trip.
  const motion =
    !held && source === 'demo' && mode !== 'lloyd' ? stage?.model?.preview?.(frame.view[2]) : null;
  if (motion && busy) return;
  if (!heldGray && !drawSource(motion?.width(analysis.width))) return;
  if (motion) activePreview = motion;
  const gray =
    pendingFrame?.gray ?? spareGray ?? new Float32Array(analysis.width * analysis.height);
  if (gray === spareGray) spareGray = null;
  if (heldGray) gray.set(heldGray);
  else {
    const rgba = ctx.getImageData(0, 0, analysis.width, analysis.height).data;
    convertColor(rgba, gray);
    if (held || $('showSource').checked)
      previewCtx.drawImage(analysis, 0, 0, preview.width, preview.height);
    // Keep an immutable copy: the submitted/recycled buffer belongs to the worker.
    if (held) {
      heldGray = gray.slice();
      heldRGBA = rgba;
    }
  }
  if (autoPending) {
    autoPending = false;
    startAutoTone(heldGray || gray);
  }
  if (histogramVisible() && now - histogramAt >= 125) {
    refreshHistogram(heldGray || gray);
    histogramAt = now;
  }
  if (heldToned) gray.set(heldToned);
  else {
    tone.apply(gray, look.lightMode);
    if (held) {
      heldToned = gray.slice();
      heldInputVersion = ++inputSequence;
    }
  }
  const inputVersion = held ? heldInputVersion : ++inputSequence;
  lastCapture = now;
  lastVideoTime = media.frameNumber();
  dirty = false;
  queueFrame(gray, now, inputVersion, cacheInput);
}

function useCpu() {
  gpuAvailable = false;
  $('hot').disabled = true;
  $('hotTip').textContent = 'Hot requires WebGPU';
  applyLook({ ...look, hot: false });
  showNotice('WebGPU is unavailable. Using a smaller print on the CPU.');
}

function showNotice(message) {
  $('sourceHint').textContent = message;
  $('sourceHint').hidden = !message;
}
function histogramVisible() {
  return !$('settings').hidden && $('imageGroup').open;
}
$('imageGroup').addEventListener('toggle', () => {
  if (histogramVisible() && heldGray) refreshHistogram(heldGray);
});
mountToolbar({
  showNotice,
  redraw: () => {
    if (latestDots) present();
  },
  opened() {
    if (!histogramVisible()) return;
    histogramAt = -Infinity;
    if (heldGray) refreshHistogram(heldGray);
    else if (tone.stats) drawHistogram($('histogram'), tone, look.lightMode);
  },
});

const media = mountMedia({
  video,
  setSource,
  showNotice,
  clearCapture() {
    cancelAutoTone();
    heldGray = heldToned = heldRGBA = colorFit = null;
    $('colorMixStatus').textContent = 'Refit samples the current frame.';
  },
});
const lookForSource = sourceLooks();
function setSource(next, name) {
  const previous = look;
  look = lookForSource(look, source, next);
  source = next;
  renderLook();
  if (look !== previous) colorChanged();
  refreshPresets?.();
  frame.reset(next === 'demo' ? currentScene : null);
  syncScenePickers();
  $('sourceName').textContent = name ?? '';
  showNotice('');
  $('demo').hidden = next === 'demo' || !currentScene;
  $('demo').title = 'Return to ' + (currentScene?.name ?? 'scene');
  $('camera').setAttribute('aria-pressed', String(next === 'camera'));
  $('cameraTip').textContent = next === 'camera' ? 'Stop camera · C' : 'Camera · C';
  canvas.setAttribute(
    'aria-label',
    next === 'demo'
      ? 'Stippling of ' + (currentScene?.name ?? 'scene')
      : next === 'camera'
        ? 'Live camera stippling'
        : 'Stippled file'
  );
  paused = next === 'demo' && !!currentScene?.paused;
  updatePause();
  lastCompleted = 0;
  fps = 0;
  reset();
}
function updatePause() {
  const label = paused ? 'Play' : 'Pause';
  $('pauseTip').textContent = label + ' · Space';
  $('pause').setAttribute('aria-label', label);
  $('pause').classList.toggle('is-frozen', paused);
  const isStill = source === 'image';
  $('pause').hidden = !!isStill;
  $('liveIndicator').hidden = !!(isStill || paused);
  if (source === 'demo' && currentScene)
    canvas.setAttribute('aria-label', 'Stippling of ' + currentScene.name);
  $('liveIndicator').setAttribute(
    'aria-label',
    paused ? 'Frozen' : isStill ? 'Still image' : 'Animated'
  );
}
$('pause').addEventListener('click', async () => {
  if (frame.spinning) frame.stop();
  paused = !paused;
  dirty = true;
  pendingFrame = null;
  heldGray = null;
  heldToned = null;
  heldRGBA = null;
  lastCapture = 0;
  if (
    paused &&
    source === 'demo' &&
    sceneReady() &&
    Number.isFinite(stage.lastTime) &&
    analysis.width === stage.canvas.width
  ) {
    // Reuse the most recent capture. A presented GPU canvas may no longer
    // have its previous color buffer by the time someone pauses.
    if (!currentScene?.frameTime) time = stage.lastTime;
    heldRGBA = ctx.getImageData(0, 0, analysis.width, analysis.height).data;
    heldGray = convertColor(heldRGBA, new Float32Array(analysis.width * analysis.height));
    previewCtx.drawImage(analysis, 0, 0, preview.width, preview.height);
  }
  updatePause();
  lastCompleted = 0;
  lastDispatch = 0;
  lastVideoTime = -1;
  if (source !== 'demo' && source !== 'image') {
    if (paused) video.pause();
    else {
      try {
        await video.play();
      } catch {
        paused = true;
        updatePause();
      }
    }
  }
});
$('reset').addEventListener('click', () => reset({ preserveCapture: true }));
$('mirror').addEventListener('change', () => {
  if (source === 'camera') reset();
});
function convertColor(rgba, gray) {
  const amount = look.colorSeparation / 100;
  if (amount && !colorFit) {
    colorFit = fitColorMix(rgba);
    $('colorMixStatus').textContent =
      colorFit.signal > 0.02 ? 'Mix held for this source.' : 'Little color separation to recover.';
  }
  rgbaToGray(rgba, gray, colorMixAt(colorFit, amount));
  return source === 'demo' ? captureTone.apply(gray) : gray;
}
function colorChanged() {
  $('colorSeparationValue').textContent = $('colorSeparation').value + '%';
  $('colorMixFooter').hidden = look.colorSeparation === 0;
  $('refitColor').disabled = look.colorSeparation === 0;
  if (heldRGBA && heldGray) convertColor(heldRGBA, heldGray);
  toneChanged();
}
$('refitColor').addEventListener('click', () => {
  colorFit = null;
  colorChanged();
});
function toneChanged() {
  cancelAutoTone();
  const settings = Object.fromEntries(TONE_KEYS.map((key) => [key, look[key]]));
  $('resetTone').dataset.edited = String(
    look.colorSeparation > 0 || TONE_KEYS.some((key) => settings[key] !== TONE_DEFAULTS[key])
  );
  tone.set(settings);
  heldToned = null;
  pendingFrame = null;
  dirty = true;
  lastCapture = 0;
  histogramAt = -Infinity;
  for (const key of TONE_KEYS) {
    const value = settings[key],
      sign = value > 0 ? '+' : '';
    $(key + 'Value').textContent = sign + (key === 'exposure' ? value.toFixed(1) + ' EV' : value);
  }
  if (heldGray && histogramVisible()) refreshHistogram(heldGray);
}
$('autoTone').addEventListener('click', () => {
  cancelAutoTone();
  $('autoTone').disabled = true;
  $('autoTone').textContent = 'Auto…';
  if (heldGray) startAutoTone(heldGray);
  else {
    autoPending = true;
    dirty = true;
    lastCapture = 0;
  }
});
$('resetTone').addEventListener('click', () => {
  cancelAutoTone();
  applyLook({ ...look, ...TONE_DEFAULTS, colorSeparation: 0 });
});

function renderLook() {
  for (const key of lookKeys) {
    if (key === 'hot') continue;
    const control = $(key);
    if (typeof look[key] === 'boolean') control.checked = look[key];
    else if (Number(control.value) !== look[key]) {
      if (control.tagName === 'SELECT')
        control.value = [...control.options].find((o) => +o.value === look[key]).value;
      else control.value = look[key];
    }
  }
  $('hot').setAttribute('aria-pressed', String(look.hot));
  $('mixingControls').hidden = !look.hot;
  $('optimizerControls').hidden = look.hot;
  $('detailSize').disabled = mode === 'lloyd';
  $('orientationHint').hidden = !look.showOrientation;
  $('count').max = mode === 'lloyd' ? cpuBudgetLimit : 250000;
  $('count').value = effectiveBudget();
  $('countValue').textContent = effectiveBudget().toLocaleString();
  $('markSizeValue').textContent = look.markSize + '%';
  $('inkValue').textContent = look.ink + '%';
  $('roundsValue').textContent = look.rounds + ' / 4';
  $('mixingAmountValue').textContent = look.mixingAmount + '%';
  $('polarityToggle').setAttribute('aria-pressed', String(look.lightMode));
  $('polarityToggleTip').textContent = look.lightMode ? 'Dark on light' : 'Light on dark';
  document.documentElement.dataset.theme = look.lightMode ? 'dark' : 'light';
  document.querySelector('meta[name="theme-color"]').content = look.lightMode
    ? '#141619'
    : '#faf9f3';
  $('markLabel').textContent = look.lightMode ? 'Light' : 'Ink';
  $('polarityHint').textContent = look.lightMode
    ? 'Light follows brightness.'
    : 'Ink follows darkness.';
}

function applyLook(input) {
  const previous = look,
    previousMode = mode;
  look = normalizeLook(input);
  if (look.hot && gpuAvailable === false) {
    look.hot = false;
    showNotice('Hot requires WebGPU. The other preset settings are applied.');
  }
  mode = gpuAvailable === false ? 'lloyd' : look.hot ? 'mixing' : 'transport';
  renderLook();
  const changed = (key) => previous[key] !== look[key];
  if (changed('markSize')) {
    latestRadius = (nominalRadius * look.markSize) / 100;
    present();
  }
  const polarity = changed('lightMode');
  const restart =
    mode !== previousMode || changed('count') || changed('detailSize') || (polarity && !look.hot);
  if (changed('smoothMixing')) resetPresentation();
  if (polarity && stage?.model?.setPolarity) {
    stage.model.setPolarity(look.lightMode);
    // The backdrop is part of the capture, including on a paused scene.
    if (source === 'demo') heldGray = heldRGBA = null;
  }
  if (polarity || changed('colorSeparation')) colorChanged();
  else if (TONE_KEYS.some(changed)) toneChanged();
  else if (changed('ink') || changed('count')) cancelAutoTone();
  if (restart) {
    if (polarity) {
      latestDots = null;
      latestVoronoi = null;
      render?.(new Float32Array());
    }
    compute = 0;
    fps = 0;
    lastCompleted = 0;
    reset({ preserve: mode !== previousMode && !polarity, preserveCapture: true });
  } else if (polarity || changed('showOrientation') || changed('showVoronoi')) {
    resetColors();
    resetPresentation();
    latestVoronoi = null;
    present();
    requestColors();
  }
  if (
    changed('ink') ||
    changed('rounds') ||
    changed('blueNoise') ||
    changed('showVoronoi') ||
    changed('showOrientation')
  )
    dirty = true;
  lastVideoTime = -1;
  refreshPresets?.();
}

for (const key of lookKeys.filter((key) => key !== 'hot')) {
  const control = $(key);
  if (key === 'count')
    control.addEventListener('input', () => {
      $('countValue').textContent = (+control.value).toLocaleString();
    });
  const event = control.type === 'range' && key !== 'count' ? 'input' : 'change';
  control.addEventListener(event, () =>
    applyLook({ ...look, [key]: control.type === 'checkbox' ? control.checked : +control.value })
  );
}
$('polarityToggle').addEventListener('click', () =>
  applyLook({ ...look, lightMode: !look.lightMode })
);
$('hot').addEventListener('click', () => applyLook({ ...look, hot: !look.hot }));
$('showSource').addEventListener('change', () => {
  document.querySelector('.source-preview').hidden = !$('showSource').checked;
});

const setPrintReady = mountPrintControls({
  showNotice,
  snapshot() {
    const name = source === 'demo' ? currentScene?.name : source === 'camera' ? 'camera' : 'print';
    const animated = timeline.receivedAt !== null;
    // Both writers consume the same moment, including orientation colors.
    const args = [
      animated ? timeline.sample(performance.now(), latestRadius, trackColors) : latestDots,
      latestRadius,
      look.showVoronoi ? latestVoronoi : null,
      canvas.clientWidth,
      look.lightMode,
      animated ? timeline.sampledColors : directColors,
    ];
    return { name, args };
  },
});

window.addEventListener('resize', () => {
  if (latestDots) present();
  if (tone.stats && histogramVisible()) drawHistogram($('histogram'), tone, look.lightMode);
});
window.addEventListener('pagehide', () => {
  media.dispose();
  resetColors();
  worker.terminate();
  URL.revokeObjectURL(workerURL);
  closing = true;
  if (!scenePicker.disabled) stage?.dispose();
});
window.addEventListener('pageshow', (event) => {
  if (event.persisted) location.reload();
});
document.addEventListener('visibilitychange', () => {
  pendingFrame = null;
  lastCapture = 0;
  lastCompleted = 0;
  lastDispatch = 0;
  lastVideoTime = -1;
});
renderLook();
refreshPresets = mountPresets({
  readSource: () => source,
  readLook: () => ({ ...look }),
  applyLook: (next) => {
    cancelAutoTone();
    applyLook(next);
  },
  notice: showNotice,
});
toneChanged();
updatePause();
loadScene(initial);
reset();
requestAnimationFrame(tick);
