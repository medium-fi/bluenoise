// Test one isometry for the entire picture. It is a change of coordinates
// for the density solve. Never use a patch displacement as a dot velocity.
// Zero padding in ink space charges the shift for exposing the image edges.
export function register(before, after, w, h) {
  if (!before) return [0, 0, 0, false];
  const limit = Math.min(12, (Math.min(w, h) / 10) | 0);
  const step = Math.max(1, Math.floor(w / 42));
  let changed = 0;
  let same = 0,
    bx = 0,
    by = 0;
  const samples = new Int32Array((Math.ceil(w / step) + 1) * (Math.ceil(h / step) + 1));
  let n = 0;
  for (let y = limit; y < h - limit; y += step) {
    for (let x = limit; x < w - limit; x += step) {
      const k = Math.imul(y * w + x, 0x9e3779b1) >>> 0;
      const u = x + ((k >>> 16) % step),
        v = y + ((Math.imul(k, 0x85ebca6b) >>> 12) % step);
      if (u >= w - limit || v >= h - limit) continue;
      const i = u + w * v;
      samples[n++] = i;
      same += (before[i] - after[i]) ** 2;
      const delta = Math.abs(before[i] - after[i]);
      if (delta > 0.002) changed++;
    }
  }
  // Fraction of active samples determines how strongly to suppress
  // low-level fluctuations in the derivative. No per-point motion veto.
  if (!n) return [0, 0, 0, false];
  const damp = Math.max(0, Math.min(1, (changed / n - 0.25) / 0.4));
  const noise = damp > 0 ? damp * damping(before, after, w, h) : 0;
  const fallback = [0, 0, noise, false];
  if (same < n * 0.00002) return fallback;
  // Early termination is exact for the sampled sum of nonnegative costs.
  let best = same * 0.12;
  for (let dy = -limit; dy <= limit; dy++)
    for (let dx = -limit; dx <= limit; dx++) {
      const off = dy * w + dx;
      let cost = n * 1e-8 * (dx * dx + dy * dy);
      for (let k = 0; k < n && cost < best; k++) {
        const i = samples[k];
        cost += (before[i] - after[i + off]) ** 2;
      }
      if (cost < best) {
        best = cost;
        bx = dx;
        by = dy;
      }
    }
  if (!bx && !by) return fallback;
  // Confirm on a denser, independent set, including the border. Otherwise
  // a localized occlusion could drag an unchanged background across the page.
  let residual = 0,
    zero = 0;
  for (let y = 0; y < h; y += 3)
    for (let x = (y / 3) % 3; x < w; x += 3) {
      const i = y * w + x;
      const next =
        x + bx < 0 || y + by < 0 || x + bx >= w || y + by >= h ? 1 : after[i + bx + w * by];
      residual += (before[i] - next) ** 2;
      if (x - bx < 0 || y - by < 0 || x - bx >= w || y - by >= h) residual += (after[i] - 1) ** 2;
      zero += (before[i] - after[i]) ** 2;
    }
  return residual < 0.18 * zero ? [bx, by, 0, residual < 1e-10] : fallback;
}

// Estimate the frame-wide noise scale from the median absolute change of
// 4 x 4 means. Each block casts a bounded vote for change beyond the
// grain floor. This sets a single gain for the entire transport field.
function damping(before, after, w, h) {
  // Bin a block mean in units of 1/512. Cap each vote at 1/8, so
  // a single bright pixel cannot switch the whole image to fast response.
  const bins = new Uint32Array(65);
  // Jitter the grid deterministically to avoid locking onto stripe edges.
  const stride = Math.max(4, Math.floor(w / 92));
  let count = 0;
  for (let y = 0; y < h; y += stride)
    for (let x = 0; x < w; x += stride) {
      const k = Math.imul(y * w + x, 0x9e3779b1) >>> 0;
      const u = x + ((k >>> 16) % stride),
        v = y + ((Math.imul(k, 0x85ebca6b) >>> 12) % stride);
      if (u + 3 >= w || v + 3 >= h) continue;
      let sum = 0;
      for (let j = v * w + u; j < (v + 4) * w + u; j += w) {
        sum +=
          before[j] +
          before[j + 1] +
          before[j + 2] +
          before[j + 3] -
          after[j] -
          after[j + 1] -
          after[j + 2] -
          after[j + 3];
      }
      bins[Math.min(64, Math.round(Math.abs(sum) * 32))]++;
      count++;
    }
  if (!count) return 1;
  let total = 0,
    median = 0;
  while ((total += bins[median]) < count * 0.5) median++;
  // 4.5 median absolute deviations is about 3 standard deviations.
  const floor = Math.min(60, Math.max(6, 4.5 * median));
  let energy = 0;
  for (let j = Math.ceil(floor); j <= 64; j++) energy += bins[j] * (j - floor) ** 2;
  const signal = energy / (count * 512 * 512);
  const t = Math.min(1, signal / 0.000014);
  // During a scene-wide change the median can include real motion.
  // A broad upper tail is evidence for a rapid update in its own right.
  const large = Math.max(0, Math.min(1, (bins[64] / count - 0.003) / 0.022));
  return (1 - 0.9 * t * (2 - t)) * (1 - large * large * (3 - 2 * large));
}
