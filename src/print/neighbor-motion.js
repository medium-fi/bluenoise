// A change of population can open or close a small gap in a single solve.
// Separate that motion from the travel of the whole neighborhood. The only
// input here is two sets of solved positions, in the studio's 4:3 frame.
const aspect = 0.75;

export class NeighborMotion {
  // Reuse the identity match already made for opacity. previous[j] is the
  // position of survivor j in the previous frame's packed vertex array.
  prepare(count) {
    if (!this.previous || this.previous.length < count) {
      const size = Math.ceil(1.2 * count);
      this.previous = new Int32Array(size);
      this.next = new Int32Array(size);
    }
  }

  build(vertices, old, alive, radius, advance) {
    const count = vertices.length / 3;
    if (!this.data || this.data.length < 2 * count)
      this.data = new Float32Array(Math.ceil(2.4 * count));
    const offsets = this.data.subarray(0, 2 * count);
    offsets.fill(0);
    // The grid is just a search index. Distances and weights are continuous
    // across cell boundaries. Use the nominal radius, independent of mark size.
    const reach = 8 * radius;
    const cols = Math.ceil(1 / reach) + 3;
    const cells = cols * (Math.ceil(aspect / reach) + 3);
    if (!this.heads || this.heads.length < cells) this.heads = new Int32Array(cells);
    this.heads.fill(-1, 0, cells);
    for (let i = 0; i < alive; i++) {
      const k = 3 * i;
      if (vertices[k + 2] !== 1) continue;
      const b =
        (1 + Math.floor((vertices[k + 1] * aspect) / reach)) * cols +
        1 +
        Math.floor(vertices[k] / reach);
      this.next[i] = this.heads[b];
      this.heads[b] = i;
    }
    let changed = false;
    for (let i = 0; i < count; i++) {
      const k = 3 * i,
        phase = vertices[k + 2];
      if (phase === 1) continue;
      const x = vertices[k],
        y = vertices[k + 1];
      if (x < 0 || x > 1 || y < 0 || y > 1) continue;
      const remaining = (i < alive ? 1 - phase : -phase) - advance;
      if (remaining <= 0) continue;
      const b = Math.floor((y * aspect) / reach) * cols + Math.floor(x / reach);
      const amount = Math.min(1, 1.5 * remaining) * (1 - 4 * advance * advance);
      if (this.fit(vertices, old, x, y, b, cols, reach, amount, i < alive)) changed = true;
    }
    return changed ? offsets : null;
  }

  // Scratch space for one ring of neighbors, storing index, unit direction
  // and weight. Leave unusually crowded or one-sided groups alone.
  ring = new Float64Array(4 * 128);

  fit(v, old, x, y, first, cols, reach, amount, arriving) {
    const a = this.ring,
      radius = reach / 8;
    let num = 0,
      weight = 0,
      sx = 0,
      sy = 0,
      dx = 0,
      dy = 0,
      speed2 = 0;
    for (let row = first; row <= first + 2 * cols; row += cols) {
      for (let h = row; h <= row + 2; h++) {
        for (let j = this.heads[h]; j >= 0; j = this.next[j]) {
          const p = 3 * j,
            q = this.previous[j];
          const rx = v[p] - x,
            ry = aspect * (v[p + 1] - y),
            d2 = rx * rx + ry * ry;
          if (d2 >= reach * reach || d2 === 0) continue;
          if (num === a.length) return false;
          const w = (1 - d2 / (reach * reach)) ** 4;
          const len = Math.sqrt(d2);
          const vx = v[p] - old[q],
            vy = aspect * (v[p + 1] - old[q + 1]);
          weight += w;
          sx += (w * rx) / len;
          sy += (w * ry) / len;
          dx += w * vx;
          dy += w * vy;
          speed2 += w * (vx * vx + vy * vy);
          a[num++] = j;
          a[num++] = rx / len;
          a[num++] = ry / len;
          a[num++] = w;
        }
      }
    }
    if (num < 12 || weight < 0.3) return false;
    // Fast edges can contain two unrelated motions. A common pan has zero
    // variance, even when the entire print is moving quickly.
    const variance = Math.max(0, (speed2 - (dx * dx + dy * dy) / weight) / weight);
    const confidence = 1 - variance / (0.36 * radius * radius);
    if (confidence <= 0) return false;

    // Project the measured displacements onto one radial expansion or
    // contraction. Centering the directions makes their weighted sum zero:
    // the correction leaves the group's centroid exactly where it was.
    sx /= weight;
    sy /= weight;
    let norm = 0,
      dot = 0,
      peak = 0,
      used = 0;
    for (let j = 0; j < num; j += 4) {
      const i = a[j],
        p = 3 * i,
        q = this.previous[i],
        w = a[j + 3];
      const ux = (a[j + 1] - sx) * w,
        uy = (a[j + 2] - sy) * w;
      a[j + 1] = ux;
      a[j + 2] = uy;
      const length2 = ux * ux + uy * uy;
      norm += length2;
      peak = Math.max(peak, length2);
      dot += ux * (v[p] - old[q]) + uy * aspect * (v[p + 1] - old[q + 1]);
      used = Math.max(used, this.data[2 * i] ** 2 + (aspect * this.data[2 * i + 1]) ** 2);
    }
    if (norm < 0.035 || (arriving ? dot : -dot) <= 1e-4 * radius) return false;
    // Bound overlapping contributions together, scaling the complete ring.
    const limit = (0.5 * radius - Math.sqrt(used)) / Math.sqrt(peak);
    if (limit <= 0) return false;
    const scale = -Math.sign(dot) * Math.min(limit, Math.abs(dot / norm) * amount * confidence);
    for (let j = 0; j < num; j += 4) {
      const p = 2 * a[j];
      this.data[p] += scale * a[j + 1];
      this.data[p + 1] += (scale * a[j + 2]) / aspect;
    }
    return true;
  }
}
