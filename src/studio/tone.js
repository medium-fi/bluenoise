export const TONE_DEFAULTS = Object.freeze({
  exposure: 0,
  contrast: 0,
  highlights: 0,
  shadows: 0,
  whites: 0,
  blacks: 0,
});
export const TONE_KEYS = Object.keys(TONE_DEFAULTS);
const clamp = (x) => Math.max(0, Math.min(1, x));
const decode = (x) => (x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4);
const encode = (x) => (x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055);

// Monotone compositions: exposure in linear light, bounded tonal lifts,
// symmetric contrast, then input/output endpoints. This is a grayscale tone
// curve, not Lightroom's proprietary/local RAW-processing model.
export function toneValue(value, settings = TONE_DEFAULTS) {
  const p = { ...TONE_DEFAULTS, ...settings };
  let x = clamp(value);
  if (p.exposure) x = clamp(encode(decode(x) * 2 ** p.exposure));
  x += (p.shadows / 100) * x * (1 - x) ** 2;
  x += (p.highlights / 100) * x * x * (1 - x);
  if (p.contrast && x > 0 && x < 1) {
    const power = 2 ** (p.contrast / 100),
      a = x ** power,
      b = (1 - x) ** power;
    x = a / (a + b);
  }
  const inputBlack = Math.max(0, -p.blacks / 100) * 0.2,
    inputWhite = 1 - Math.max(0, p.whites / 100) * 0.2;
  const outputBlack = Math.max(0, p.blacks / 100) * 0.15,
    outputWhite = 1 + Math.min(0, p.whites / 100) * 0.2;
  return (
    outputBlack + (outputWhite - outputBlack) * clamp((x - inputBlack) / (inputWhite - inputBlack))
  );
}
export class ToneMapper {
  constructor() {
    this.sourceBins = new Uint32Array(256);
    this.adjustedBins = new Uint32Array(256);
    this.set(TONE_DEFAULTS);
  }
  set(settings) {
    this.settings = { ...TONE_DEFAULTS, ...settings };
    for (const key of TONE_KEYS) {
      const limit = key === 'exposure' ? 3 : 100;
      const v = this.settings[key];
      if (!Number.isFinite(v) || Math.abs(v) > limit) throw Error('Invalid tone setting: ' + key);
    }
    this.identity = TONE_KEYS.every((key) => this.settings[key] === 0);
    this.lut = new Float32Array(4097);
    for (let i = 0; i < this.lut.length; i++) this.lut[i] = toneValue(i / 4096, this.settings);
  }
  map(x) {
    if (this.identity) return x;
    const at = clamp(x) * 4096,
      i = Math.min(4095, Math.floor(at)),
      t = at - i;
    return this.lut[i] * (1 - t) + this.lut[i + 1] * t;
  }
  apply(gray, light = false) {
    if (this.identity && !light) return gray;
    for (let i = 0; i < gray.length; i++) {
      const value = this.map(gray[i]);
      gray[i] = light ? 1 - value : value;
    }
    return gray;
  }
  histogram(raw) {
    this.sourceBins.fill(0);
    this.adjustedBins.fill(0);
    const stride = Math.max(1, Math.floor(raw.length / 8192));
    let samples = 0,
      black = 0,
      white = 0;
    for (let i = 0; i < raw.length; i += stride) {
      const source = clamp(raw[i]),
        adjusted = this.map(source);
      this.sourceBins[Math.min(255, Math.floor(source * 256))]++;
      this.adjustedBins[Math.min(255, Math.floor(adjusted * 256))]++;
      black += Number(adjusted <= 1 / 255);
      white += Number(adjusted >= 254 / 255);
      samples++;
    }
    return (this.stats = {
      samples,
      black: samples ? black / samples : 0,
      white: samples ? white / samples : 0,
    });
  }
}

export function drawHistogram(canvas, mapper, dark = false) {
  const width = Math.round(canvas.clientWidth * Math.min(globalThis.devicePixelRatio || 1, 2)),
    height = Math.round(78 * Math.min(globalThis.devicePixelRatio || 1, 2));
  if (!width) return;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = dark ? '#34373c' : '#e3e0d6';
  ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) {
    ctx.beginPath();
    ctx.moveTo((width * i) / 4, 0);
    ctx.lineTo((width * i) / 4, height);
    ctx.stroke();
  }
  // Square-root vertical scaling lets both narrow spikes and broad midtones
  // remain visible; both distributions always share the same scale.
  const max = Math.max(1, ...mapper.sourceBins, ...mapper.adjustedBins);
  function shape(bins, fill, stroke) {
    ctx.beginPath();
    ctx.moveTo(0, height);
    for (let i = 0; i < 256; i++)
      ctx.lineTo((i / 255) * width, height - 2 - Math.sqrt(bins[i] / max) * (height - 5));
    ctx.lineTo(width, height);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }
  shape(mapper.sourceBins, dark ? '#55596399' : '#b6b3aa88');
  shape(mapper.adjustedBins, dark ? '#d3976c70' : '#a95e423e', dark ? '#d3976c' : '#a95e42');
}
