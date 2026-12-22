// Sixfold bond order on ordinary Delaunay edges in source pixel coordinates.
// Reversing a bond leaves exp(6iθ) unchanged, so each edge serves both ends.
export function orientationColors(diagram, light = false) {
  const { points, triangles, halfedges } = diagram,
    n = points.length / 2;
  const re = new Float32Array(n),
    im = new Float32Array(n),
    degree = new Uint32Array(n);
  if (n >= 3 && !diagram.collinear)
    for (let e = 0; e < triangles.length; e++) {
      if (halfedges[e] >= 0 && halfedges[e] < e) continue;
      const a = triangles[e],
        b = triangles[e % 3 === 2 ? e - 2 : e + 1];
      const dx = points[2 * b] - points[2 * a],
        dy = points[2 * b + 1] - points[2 * a + 1],
        r2 = dx * dx + dy * dy;
      if (!(r2 > 0)) continue;
      const c = (dx * dx - dy * dy) / r2,
        s = (2 * dx * dy) / r2;
      const x = c * (4 * c * c - 3),
        y = s * (3 - 4 * s * s);
      re[a] += x;
      re[b] += x;
      im[a] += y;
      im[b] += y;
      degree[a]++;
      degree[b]++;
    }
  const rgb = new Uint8Array(3 * n),
    value = light ? 244 : 189;
  for (let i = 0; i < n; i++) {
    const hue = (Math.atan2(im[i], re[i]) * 3) / Math.PI + 6;
    const saturation = degree[i] >= 3 ? Math.min(1, Math.hypot(re[i], im[i]) / degree[i]) : 0;
    for (let k = 0; k < 3; k++) {
      const sector = (hue + 5 - 2 * k) % 6;
      rgb[3 * i + k] = Math.round(
        value * (1 - saturation * Math.max(0, Math.min(sector, 4 - sector, 1)))
      );
    }
  }
  return rgb;
}

// Slots can change when particles die. Keep a lookup only when the incoming
// color snapshot needs reordering, or a fading track needs its previous color.
export class OrientationPalette {
  constructor(ids, rgb) {
    this.ids = ids;
    this.rgb = rgb;
  }
  slot(id) {
    if (!this.slots) {
      this.slots = new Map();
      for (let i = 0; i < this.ids.length; i++) this.slots.set(this.ids[i], i);
    }
    return this.slots.get(id);
  }
  forIds(ids, neutral, previous = null) {
    if (
      this.ids === ids ||
      (ids.length === this.ids.length && ids.every((id, i) => id === this.ids[i]))
    )
      return this.rgb;
    const out = new Uint8Array(ids.length * 3);
    for (let i = 0; i < ids.length; i++) {
      let j = this.slot(ids[i]),
        source = this.rgb;
      if (j === undefined && previous) {
        j = previous.slot(ids[i]);
        source = previous.rgb;
      }
      if (j === undefined) {
        out.fill(neutral, i * 3, i * 3 + 3);
        continue;
      }
      for (let k = 0; k < 3; k++) out[3 * i + k] = source[3 * j + k];
    }
    return out;
  }
}
