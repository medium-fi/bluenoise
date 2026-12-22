import { TONE_DEFAULTS, TONE_KEYS, ToneMapper, toneValue } from './tone.js';

export const AUTO_LIMITS = Object.freeze({
  newClipping: 0.002,
  meanMass: 0.02,
  relativeMass: 0.1,
  redistributedMass: 0.03,
});
const clamp = (x) => Math.max(0, Math.min(1, x));
const density = (x, light, ink) => clamp((light ? x : 1 - x) * ink);
// Endpoint-preserving candidates: Auto never fogs pure paper or pure black.
const bounds = {
  exposure: [0, 0.6],
  contrast: [0, 40],
  shadows: [-40, 40],
  highlights: [-40, 40],
  blacks: [-30, 0],
  whites: [0, 30],
};
const order = ['contrast', 'shadows', 'highlights', 'exposure', 'blacks', 'whites'];
const EPS = 1 / 255;

// Validate the final, interpolated curve on the full captured frame, not merely
// histogram bin centers. Returns density diagnostics in units of the dot budget.
function* assessSteps(raw, settings, { light = false, ink = 1 } = {}) {
  const tone = new ToneMapper();
  tone.set(settings);
  let before = 0,
    after = 0,
    redistributed = 0,
    black = 0,
    white = 0;
  for (let i = 0; i < raw.length; i++) {
    const x = raw[i],
      y = Math.fround(tone.map(x)),
      a = density(x, light, ink),
      b = density(y, light, ink);
    before += a;
    after += b;
    redistributed += Math.abs(b - a);
    black += Number(x > EPS && y <= EPS);
    white += Number(x < 1 - EPS && y >= 1 - EPS);
    if ((i + 1) % 65536 === 0) yield;
  }
  const n = Math.max(1, raw.length);
  before /= n;
  after /= n;
  redistributed /= n;
  const massLimit = Math.min(AUTO_LIMITS.meanMass, AUTO_LIMITS.relativeMass * before);
  return {
    before,
    after,
    massDelta: after - before,
    massLimit,
    redistributed,
    newBlack: black / n,
    newWhite: white / n,
    safe:
      Math.abs(after - before) <= massLimit + 1e-7 &&
      redistributed <= AUTO_LIMITS.redistributedMass + 1e-7 &&
      black / n <= AUTO_LIMITS.newClipping &&
      white / n <= AUTO_LIMITS.newClipping,
  };
}

export function assessAutoTone(raw, settings, options = {}) {
  const steps = assessSteps(raw, settings, options);
  let result;
  do {
    result = steps.next();
  } while (!result.done);
  return result.value;
}

// Generator lets the browser yield between small search steps. Capture is copied
// before the first yield, so transferring/recycling the live input is safe.
// Always fits the raw source from neutral, making repeated clicks idempotent.
export function* autoToneSteps(input, { light = false, ink = 1 } = {}) {
  if (!(ink > 0 && Number.isFinite(ink))) throw Error('Invalid ink/light amount');
  const raw = input.slice(),
    counts = new Uint32Array(256),
    sums = new Float64Array(256);
  for (let i = 0; i < raw.length; i++) {
    const x = raw[i];
    if (!Number.isFinite(x) || x < 0 || x > 1) throw Error('Invalid source luminance');
    const k = Math.min(255, Math.floor(x * 256));
    counts[k]++;
    sums[k] += x;
    if ((i + 1) % 65536 === 0) yield;
  }
  const bins = [];
  let interior = 0,
    baseMass = 0;
  for (let i = 0; i < 256; i++)
    if (counts[i]) {
      const x = sums[i] / counts[i],
        weight = counts[i] / Math.max(1, raw.length),
        detail = x > EPS && x < 1 - EPS;
      bins.push({ x, weight, detail });
      baseMass += weight * density(x, light, ink);
      if (detail) interior += weight;
    }
  const neutral = { ...TONE_DEFAULTS };
  function quantile(q) {
    let sum = 0;
    for (const bin of bins)
      if (bin.detail) {
        sum += bin.weight;
        if (sum >= q * interior) return bin.x;
      }
    return bins.at(-1)?.x ?? 0;
  }
  const lo = quantile(0.05),
    hi = quantile(0.95),
    pivot = quantile(0.5),
    span = hi - lo;
  if (!raw.length || interior < 0.02 || span < 0.04)
    return { settings: neutral, reason: 'flat', changed: false };
  const gain = 1 + 0.3 * clamp((0.85 - span) / 0.6);
  if (gain <= 1.005) return { settings: neutral, reason: 'balanced', changed: false };
  const massLimit = Math.min(AUTO_LIMITS.meanMass, AUTO_LIMITS.relativeMass * baseMass);
  function score(settings) {
    let fit = 0,
      after = 0,
      move = 0,
      black = 0,
      white = 0;
    for (const { x, weight, detail } of bins) {
      const y = toneValue(x, settings),
        a = density(x, light, ink),
        b = density(y, light, ink);
      after += weight * b;
      move += weight * Math.abs(b - a);
      if (x > EPS && y <= EPS) black += weight;
      if (x < 1 - EPS && y >= 1 - EPS) white += weight;
      if (detail) {
        const target = clamp(pivot + gain * (x - pivot));
        fit += (weight * ((y - target) ** 2 + 0.025 * (y - x) ** 2)) / interior;
      }
    }
    if (
      Math.abs(after - baseMass) > massLimit ||
      move > AUTO_LIMITS.redistributedMass ||
      black > AUTO_LIMITS.newClipping ||
      white > AUTO_LIMITS.newClipping
    )
      return Infinity;
    let regularity = 0;
    for (const key of TONE_KEYS)
      regularity += (settings[key] / Math.max(...bounds[key].map(Math.abs))) ** 2;
    return fit + 0.00002 * regularity;
  }
  let best = { ...neutral },
    bestScore = score(best);
  const initialScore = bestScore;
  for (const scale of [1, 1, 0.5, 0.2])
    for (const key of order) {
      const step =
        key === 'exposure'
          ? Math.max(0.1, 0.2 * scale)
          : Math.max(1, Math.round((key === 'blacks' || key === 'whites' ? 5 : 10) * scale));
      const origin = best;
      for (const sign of [-1, 1]) {
        const value = Math.max(
          bounds[key][0],
          Math.min(bounds[key][1], Math.round((origin[key] + sign * step) * 10) / 10)
        );
        if (value === origin[key]) continue;
        const candidate = { ...origin, [key]: value },
          valueScore = score(candidate);
        if (valueScore < bestScore - 1e-12) {
          best = candidate;
          bestScore = valueScore;
        }
      }
      yield;
    }
  if (bestScore >= initialScore * 0.98)
    return { settings: neutral, reason: 'balanced', changed: false };
  // Histogram fitting is approximate; only promote a candidate passing the full
  // frame checks. If needed, damp toward neutral and recheck the actual LUT.
  for (const amount of [1, 0.75, 0.5, 0.25]) {
    const settings = Object.fromEntries(
      TONE_KEYS.map((key) => [
        key,
        key === 'exposure'
          ? Math.round(best[key] * amount * 10) / 10
          : Math.round(best[key] * amount),
      ])
    );
    yield;
    const assessment = yield* assessSteps(raw, settings, { light, ink });
    if (assessment.safe && score(settings) < initialScore * 0.98)
      return {
        settings,
        reason: 'adjusted',
        changed: TONE_KEYS.some((key) => settings[key] !== 0),
        assessment,
      };
  }
  return { settings: neutral, reason: 'balanced', changed: false };
}
