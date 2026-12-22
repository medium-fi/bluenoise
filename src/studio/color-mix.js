// A fixed, convex RGB projection of display-encoded input. No local filters or
// per-frame adaptation: changing pixel position cannot change its gray value.
export const NATURAL_MIX = Object.freeze([0.2126, 0.7152, 0.0722]);
const U = [Math.SQRT1_2, -Math.SQRT1_2, 0],
  V = [1 / Math.sqrt(6), 1 / Math.sqrt(6), -2 / Math.sqrt(6)];

export function fitColorMix(rgba) {
  const n = rgba.length / 4;
  if (!Number.isInteger(n)) throw Error('Expected RGBA pixels');
  const samples = Math.min(n, 16384),
    bins = Array.from({ length: 32 }, () => new Float64Array(6));
  let mr = 0,
    mg = 0,
    mb = 0,
    sy = 0,
    ya = 0,
    yb = 0,
    sa = 0,
    sb = 0;
  for (let i = 0; i < samples; i++) {
    // One deterministic jittered sample per stratum avoids a fixed pixel stride.
    const jitter = ((Math.imul(i + 1, 2654435761) >>> 0) + 0.5) / 4294967296;
    const j = 4 * Math.min(n - 1, Math.floor(((i + jitter) * n) / samples));
    const r = rgba[j] / 255,
      g = rgba[j + 1] / 255,
      b = rgba[j + 2] / 255;
    const y = NATURAL_MIX[0] * r + NATURAL_MIX[1] * g + NATURAL_MIX[2] * b;
    const a = U[0] * r + U[1] * g,
      c = V[0] * r + V[1] * g + V[2] * b;
    const bin = bins[Math.min(31, Math.floor(y * 32))];
    bin[0]++;
    bin[1] += a;
    bin[2] += c;
    bin[3] += a * a;
    bin[4] += a * c;
    bin[5] += c * c;
    mr += r;
    mg += g;
    mb += b;
    sy += y;
    ya += y * a;
    yb += y * c;
    sa += a;
    sb += c;
  }
  let aa = 0,
    ab = 0,
    bb = 0;
  for (const [count, a, b, a2, axb, b2] of bins)
    if (count > 1) {
      aa += a2 - (a * a) / count;
      ab += axb - (a * b) / count;
      bb += b2 - (b * b) / count;
    }
  const div = Math.max(1, samples);
  aa = Math.max(0, aa / div);
  ab /= div;
  bb = Math.max(0, bb / div);
  const eigen = (aa + bb + Math.hypot(aa - bb, 2 * ab)) / 2;
  // Below this signal level, quantization and weak chroma are not worth lifting.
  const confidence = Math.max(0, Math.min(1, (Math.sqrt(eigen) - 0.02) / 0.08));
  if (!confidence)
    return { weights: [...NATURAL_MIX], samples, signal: Math.sqrt(eigen), meanShift: 0 };
  const angle = 0.5 * Math.atan2(2 * ab, aa - bb);
  let ca = Math.cos(angle),
    cb = Math.sin(angle);
  const correlation = ca * (ya - (sy * sa) / div) + cb * (yb - (sy * sb) / div);
  // Prefer agreement with existing brightness; a deterministic warm-light sign
  // resolves the genuinely equal-luma case, which has no uniquely correct order.
  if (correlation < -1e-8 || (Math.abs(correlation) <= 1e-8 && ca * U[0] + cb * V[0] < 0)) {
    ca = -ca;
    cb = -cb;
  }
  const direction = U.map((u, i) => ca * u + cb * V[i]);
  // Sum(delta)=0 and half its L1 norm <= .08: every RGB pixel shifts by <= .08.
  let scale = (0.08 * confidence) / (direction.reduce((sum, d) => sum + Math.abs(d), 0) / 2);
  for (let i = 0; i < 3; i++)
    if (direction[i] < 0) scale = Math.min(scale, NATURAL_MIX[i] / -direction[i]);
  const mean = (direction[0] * mr) / div + (direction[1] * mg) / div + (direction[2] * mb) / div;
  if (Math.abs(mean) > 0) scale = Math.min(scale, 0.015 / Math.abs(mean));
  const weights = NATURAL_MIX.map((w, i) => Math.max(0, w + scale * direction[i]));
  // Remove roundoff in the partition of unity.
  weights[1] = 1 - weights[0] - weights[2];
  return { weights, samples, signal: Math.sqrt(eigen), meanShift: scale * mean };
}

export function colorMixAt(fit, amount) {
  if (!Number.isFinite(amount) || amount < 0 || amount > 1) throw Error('Invalid color separation');
  return NATURAL_MIX.map((w, i) => w + amount * ((fit?.weights[i] ?? w) - w));
}

export function rgbaToGray(rgba, gray, weights = NATURAL_MIX) {
  if (rgba.length !== gray.length * 4) throw Error('Mismatched capture size');
  const [r, g, b] = weights;
  for (let i = 0; i < gray.length; i++)
    gray[i] = (r * rgba[4 * i] + g * rgba[4 * i + 1] + b * rgba[4 * i + 2]) / 255;
  return gray;
}
