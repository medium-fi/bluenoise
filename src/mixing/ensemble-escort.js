// A source-conditioned proposal for low-temperature soft BNOT. Each patch has
// one equal-mass two-site power pilot. Fine configurations share its change of
// centre, preferred axis and separation. Patches have fixed boundaries.
const samples = 8,
  directions = 8;
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

function cumulativeAt(engine, y, x) {
  const row = y * engine.width,
    i = Math.floor(x);
  const left = row + i ? engine.cdf[row + i - 1] : 0;
  return i === engine.width ? left : left + (x - i) * engine.density[row + i];
}

export class PilotGrid {
  constructor(width, height, budget) {
    const length = Math.sqrt((width * height) / Math.max(1, budget / 192));
    this.cols = clamp(Math.round(width / length), 1, Math.min(24, Math.max(1, width >> 3)));
    this.rows = clamp(Math.round(height / length), 1, Math.min(24, Math.max(1, height >> 3)));
    this.w = width / this.cols;
    this.h = height / this.rows;
    this.size = this.cols * this.rows;
    this.binsPerSide = budget < 16 ? 1 : 2;
    this.binCols = this.cols * this.binsPerSide;
    this.binRows = this.rows * this.binsPerSide;
    this.tileForBin = Int32Array.from(
      { length: this.binCols * this.binRows },
      (_, i) =>
        Math.floor(Math.floor(i / this.binCols) / this.binsPerSide) * this.cols +
        Math.floor((i % this.binCols) / this.binsPerSide)
    );
    this.width = width;
    this.height = height;
    this.budget = budget;
    this.xEdge = Float64Array.from(
      { length: this.cols * samples + 1 },
      (_, i) => (i * width) / (this.cols * samples)
    );
    this.axes = Array.from({ length: directions }, (_, i) => {
      const a = (i * Math.PI) / directions,
        nx = Math.cos(a),
        ny = Math.sin(a);
      const projected = Float64Array.from(
        { length: samples * samples },
        (_, j) =>
          (((j % samples) + 0.5) / samples - 0.5) * this.w * nx +
          ((Math.floor(j / samples) + 0.5) / samples - 0.5) * this.h * ny
      );
      const order = [...projected.keys()].sort((a, b) => projected[a] - projected[b]);
      return { nx, ny, c: Math.cos(2 * a), s: Math.sin(2 * a), projected, order };
    });
  }

  bin(x, y) {
    return (
      clamp(Math.floor((y * this.binRows) / this.height), 0, this.binRows - 1) * this.binCols +
      clamp(Math.floor((x * this.binCols) / this.width), 0, this.binCols - 1)
    );
  }

  orient(p, temperature) {
    let best = 0,
      z = 0;
    for (const r of p.radii) best = Math.max(best, r * r);
    p.c = 0;
    p.s = 0;
    p.radius = 0;
    for (let k = 0; k < directions; k++) {
      const r = p.radii[k],
        gap = (best - r * r) / (this.w * this.h);
      const w = temperature > 0 ? Math.exp((-4 * gap) / temperature) : Number(gap < 1e-12);
      p.weight[k] = w;
      z += w;
      p.c += w * this.axes[k].c;
      p.s += w * this.axes[k].s;
      p.radius += w * r;
    }
    p.c /= z;
    p.s /= z;
    p.radius /= z;
  }

  // Exact masses of microrectangles for the engine's piecewise-constant ink.
  // Use the row prefix already built by prepare(), including partial pixels.
  read(engine, temperature, reuse, previous) {
    const nx = this.cols * samples,
      ny = this.rows * samples;
    const result = reuse ?? {
      micro: new Float64Array(this.size * samples * samples),
      patches: [],
      bins: new Float64Array(this.binCols * this.binRows),
    };
    const micro = result.micro;
    micro.fill(0);
    result.bins.fill(0);
    result.total = engine.totalMass;
    for (let my = 0; my < ny; my++) {
      const top = (my * this.height) / ny,
        bottom = ((my + 1) * this.height) / ny;
      for (let y = Math.floor(top); y < Math.ceil(bottom); y++) {
        const dy = Math.min(bottom, y + 1) - Math.max(top, y);
        let left = cumulativeAt(engine, y, 0);
        for (let mx = 0; mx < nx; mx++) {
          const right = cumulativeAt(engine, y, this.xEdge[mx + 1]);
          const tile = (my >> 3) * this.cols + (mx >> 3);
          micro[tile * 64 + (my % 8) * 8 + (mx % 8)] += dy * (right - left);
          left = right;
        }
      }
    }
    for (let t = 0; t < this.size; t++) {
      const column = t % this.cols,
        row = Math.floor(t / this.cols);
      const old = previous?.patches[t];
      let mass = 0,
        sx = 0,
        sy = 0,
        difference = 0;
      for (let j = 0; j < 64; j++) {
        const m = micro[t * 64 + j],
          ix = j % 8,
          iy = j >> 3;
        mass += m;
        sx += m * (ix + 0.5);
        sy += m * (iy + 0.5);
        if (old) difference += Math.abs(m - previous.micro[t * 64 + j]);
        const bx = column * this.binsPerSide + ((ix * this.binsPerSide) >> 3),
          by = row * this.binsPerSide + ((iy * this.binsPerSide) >> 3);
        result.bins[by * this.binCols + bx] += m;
      }
      const p = (result.patches[t] ??= {
        weight: new Float64Array(directions),
        radii: new Float64Array(directions),
      });
      p.mass = mass;
      p.x = mass ? (sx * this.w) / (8 * mass) : this.w / 2;
      p.y = mass ? (sy * this.h) / (8 * mass) : this.h / 2;
      p.c = 0;
      p.s = 0;
      p.radius = 0;
      if (!mass) {
        p.weight.fill(0);
        continue;
      }
      if (old && old.mass && difference < 1e-10 * mass && temperature === previous.temperature) {
        p.c = old.c;
        p.s = old.s;
        p.radius = old.radius;
        p.radii.set(old.radii);
        p.weight.set(old.weight);
        continue;
      }
      for (let k = 0; k < directions; k++) {
        const { order, projected, nx, ny } = this.axes[k];
        let remaining = mass / 2,
          first = 0;
        for (const j of order) {
          const take = Math.min(remaining, micro[t * 64 + j]);
          first += take * projected[j];
          remaining -= take;
          if (remaining <= 0) break;
        }
        // The median bisector rebalances both cells for this orientation.
        const r = (p.x - this.w / 2) * nx + (p.y - this.h / 2) * ny - (2 * first) / mass;
        p.radii[k] = Math.max(0, r);
      }
      this.orient(p, temperature);
    }
    result.temperature = temperature;
    // The exact singleton law depends on the true ink centroid. Keep its
    // first moment even when a bright pixel moves within a pilot microcell.
    if (this.size === 1 && result.total > 0) {
      let sx = 0,
        sy = 0;
      for (let y = 0; y < this.height; y++)
        for (let x = 0; x < this.width; x++) {
          const m = engine.density[y * this.width + x];
          sx += (x + 0.5) * m;
          sy += (y + 0.5) * m;
        }
      result.centreX = sx / result.total;
      result.centreY = sy / result.total;
    }
    return result;
  }
}

// A triangular shift with a flat pass band around the mode leaves nearby
// thermal offsets intact. The displacement is limited before constructing
// the map, so the two ramp slopes stay strictly positive.
function smooth(t) {
  return t * t * (3 - 2 * t);
}
function bump(x, centre, end, flat) {
  if (x < centre - flat) return smooth(x / (centre - flat));
  if (x > centre + flat) return smooth((end - x) / (end - centre - flat));
  return 1;
}
function slope(x, centre, end, flat) {
  if (x < centre - flat) {
    const width = centre - flat,
      t = x / width;
    return (6 * t * (1 - t)) / width;
  }
  if (x > centre + flat) {
    const width = end - centre - flat,
      t = (end - x) / width;
    return (-6 * t * (1 - t)) / width;
  }
  return 0;
}
function safeShift(delta, c, end, flat) {
  return clamp(delta, -0.6 * (c - flat), 0.6 * (end - c - flat));
}
function transverse(x, size) {
  return smooth(clamp((4 * Math.min(x, size - x)) / size, 0, 1));
}

// Normal tail in log space, including ranks far below Float64's smallest
// probability. This erfc approximation has relative error below 1.3e-7.
function logTail(z) {
  if (z < 0.5) {
    // The power series through z^13 avoids cancellation across zero.
    const v = z * z;
    const integral =
      z *
      (1 +
        v *
          (-1 / 6 +
            v * (1 / 40 + v * (-1 / 336 + v * (1 / 3456 + v * (-1 / 42240 + v / 599040))))));
    return Math.log(0.5 - integral / Math.sqrt(2 * Math.PI));
  }
  const x = z / Math.SQRT2,
    t = 1 / (1 + 0.5 * x);
  return (
    Math.log(0.5 * t) -
    x * x -
    1.26551223 +
    t *
      (1.00002368 +
        t *
          (0.37409196 +
            t *
              (0.09678418 +
                t *
                  (-0.18628806 +
                    t *
                      (0.27886807 +
                        t *
                          (-1.13520398 +
                            t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
  );
}
function logInterval(a, b) {
  if (b <= a) return -Infinity;
  if (b <= 0) return logInterval(-b, -a);
  if (a < 0) return Math.log1p(-Math.exp(logTail(-a)) - Math.exp(logTail(b)));
  const left = logTail(a);
  return left + Math.log(-Math.expm1(logTail(b) - left));
}
function gaussianRank(x, oldCentre, newCentre, size, sigma, out, axis, jacobian) {
  if (Math.abs(oldCentre - newCentre) < 1e-12 * size) {
    out[axis] = x;
    return;
  }
  const a = -oldCentre / sigma,
    b = (size - oldCentre) / sigma,
    z = (x - oldCentre) / sigma;
  const c = -newCentre / sigma,
    d = (size - newCentre) / sigma;
  const oldZ = logInterval(a, b),
    newZ = logInterval(c, d);
  const left = logInterval(a, z),
    right = logInterval(z, b),
    lower = left < right;
  const rank = (lower ? left : right) - oldZ + newZ;
  let lo = 0,
    hi = size;
  if (x > 0 && x < size)
    for (let i = 0; i < 48; i++) {
      const mid = (lo + hi) / 2,
        q = (mid - newCentre) / sigma;
      if (lower ? logInterval(c, q) < rank : logInterval(q, d) > rank) lo = mid;
      else hi = mid;
    }
  const y = x <= 0 ? 0 : x >= size ? size : (lo + hi) / 2;
  out[axis] = y;
  if (jacobian) out[2] += 0.5 * (((y - newCentre) / sigma) ** 2 - z * z) + newZ - oldZ;
}

export class ConfigurationEscort {
  constructor(grid) {
    this.grid = grid;
    this.maps = [];
  }

  prepare(before, after, oldCount, newCount) {
    const g = this.grid;
    this.singleton = null;
    if (before.temperature !== after.temperature)
      for (const p of before.patches) if (p.mass) g.orient(p, after.temperature);
    if (g.size === 1 && oldCount === 1 && newCount === 1 && after.temperature > 0) {
      this.singleton = {
        x: before.centreX,
        y: before.centreY,
        nx: after.centreX,
        ny: after.centreY,
        sigma: Math.sqrt((g.w * g.h * after.temperature) / 2),
      };
    }
    for (let t = 0; t < g.size; t++) {
      const a = before.patches[t],
        b = after.patches[t],
        m = (this.maps[t] ??= {});
      m.active = false;
      if (!a.mass || !b.mass) continue;
      const count = Math.max(
        (oldCount * a.mass) / before.total,
        (newCount * b.mass) / after.total
      );
      const pair = clamp(count - 1, 0, 1);
      const confidence = Math.min(Math.hypot(a.c, a.s), Math.hypot(b.c, b.s));
      // An unoriented power bisector is an axis modulo pi.
      const turn =
        0.5 * Math.atan2(a.c * b.s - a.s * b.c, a.c * b.c + a.s * b.s) * confidence * pair;
      const fx = 0.15 * Math.min(a.x, g.w - a.x),
        fy = 0.15 * Math.min(a.y, g.h - a.y);
      const dx = safeShift(b.x - a.x, a.x, g.w, fx),
        dy = safeShift(b.y - a.y, a.y, g.h, fy);
      const dr = pair * (b.radius - a.radius);
      const span = 0.5 * Math.min(g.w, g.h);
      const cost = Math.abs(dx) + Math.abs(dy) + Math.abs(dr) + span * Math.abs(turn);
      if (cost < 1e-7 * Math.min(g.w, g.h)) continue;
      const scale = Math.min(1, (1.5 * Math.sqrt((g.w * g.h) / Math.max(1, count))) / cost);
      m.ax = a.x;
      m.ay = a.y;
      m.fx = fx;
      m.fy = fy;
      m.dx = dx * scale;
      m.dy = dy * scale;
      m.cx = a.x + m.dx * transverse(a.y, g.h);
      m.cy = a.y + m.dy * transverse(m.cx, g.w);
      m.R = Math.min(m.cx, g.w - m.cx, m.cy, g.h - m.cy);
      m.r0 = Math.min(a.radius, 0.85 * m.R);
      m.fr = 0.12 * Math.min(m.r0, m.R - m.r0);
      // A pilot concentrated in one microcell can have zero separation.
      // Limit radial expansion as well as compression so its centre remains
      // continuous and finite even as the separation tends to zero.
      const maxRadial = 0.6 * Math.min(m.r0 - m.fr, m.R - m.r0 - m.fr);
      m.dr = clamp(dr * scale, -maxRadial, maxRadial);
      m.angle = turn * scale;
      m.bound = Math.abs(m.dx) + Math.abs(m.dy) + Math.abs(m.dr) + m.R * Math.abs(m.angle);
      m.active = true;
    }
    return this;
  }

  // Writes pixel coordinates and, on request, log|det DT|. The twist has
  // determinant one in polar coordinates even where its angle tapers.
  point(x, y, out, jacobian = false) {
    const g = this.grid,
      col = clamp(Math.floor(x / g.w), 0, g.cols - 1),
      row = clamp(Math.floor(y / g.h), 0, g.rows - 1);
    const m = this.maps[row * g.cols + col];
    out[0] = x;
    out[1] = y;
    if (jacobian) out[2] = 0;
    if (this.singleton) {
      const a = this.singleton;
      gaussianRank(x, a.x, a.nx, g.w, a.sigma, out, 0, jacobian);
      gaussianRank(y, a.y, a.ny, g.h, a.sigma, out, 1, jacobian);
      return out;
    }
    if (!m?.active) return out;
    let u = x - col * g.w,
      v = y - row * g.h,
      det = 1;
    const dx = m.dx * transverse(v, g.h);
    if (jacobian) det *= 1 + dx * slope(u, m.ax, g.w, m.fx);
    u += dx * bump(u, m.ax, g.w, m.fx);
    const dy = m.dy * transverse(u, g.w);
    if (jacobian) det *= 1 + dy * slope(v, m.ay, g.h, m.fy);
    v += dy * bump(v, m.ay, g.h, m.fy);
    const du = u - m.cx,
      dv = v - m.cy,
      r = Math.sqrt(du * du + dv * dv);
    if (r < m.R && (m.dr || m.angle)) {
      const radialSlope = 1 + m.dr * slope(r, m.r0, m.R, m.fr);
      const rn = r + m.dr * bump(r, m.r0, m.R, m.fr);
      const stretch = r ? rn / r : radialSlope;
      if (jacobian) det *= stretch * radialSlope;
      const f = clamp((m.R - r) / (0.2 * m.R), 0, 1);
      const angle = m.angle * f * f * (3 - 2 * f),
        c = Math.cos(angle),
        s = Math.sin(angle);
      u = m.cx + stretch * (c * du - s * dv);
      v = m.cy + stretch * (s * du + c * dv);
    }
    out[0] = u + col * g.w;
    out[1] = v + row * g.h;
    if (jacobian) out[2] = Math.log(det);
    return out;
  }
}

// Sample positive changes of counting intensity inside the requested bin.
// The bin budget already accounts for the coarse pushforward. This finer
// proposal localizes a birth to the newly exposed pixels on a moving edge.
function gainSampler(e, previous, oldScale, newScale, x0, x1, y0, y1) {
  const left = Math.floor(x0),
    top = Math.floor(y0),
    cols = Math.ceil(x1) - left,
    rows = Math.ceil(y1) - top;
  const prefix = new Float64Array(cols * rows);
  let sum = 0;
  for (let iy = 0; iy < rows; iy++) {
    const y = iy + top,
      dy = Math.min(y + 1, y1) - Math.max(y, y0);
    for (let ix = 0; ix < cols; ix++) {
      const x = ix + left,
        i = y * e.width + x,
        m = Math.max(0, newScale * e.density[i] - oldScale * previous[i]);
      sum += dy * (Math.min(x + 1, x1) - Math.max(x, x0)) * m;
      prefix[iy * cols + ix] = sum;
    }
  }
  if (sum < 1e-10) return null;
  return (out) => {
    const rank = e.rng() * sum;
    let lo = 0,
      hi = prefix.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (prefix[mid] <= rank) lo = mid + 1;
      else hi = mid;
    }
    const x = left + (lo % cols),
      y = top + Math.floor(lo / cols);
    out[0] = Math.max(x, x0) + e.rng() * (Math.min(x + 1, x1) - Math.max(x, x0));
    out[1] = Math.max(y, y0) + e.rng() * (Math.min(y + 1, y1) - Math.max(y, y0));
    return out;
  };
}

// An exact restricted inverse CDF for new ink, including fractional edge
// pixels. Build the short row prefix only for bins that need insertions.
export function binSampler(e, g, bin, previous, oldScale, newScale) {
  const w = g.width / g.binCols,
    h = g.height / g.binRows,
    col = bin % g.binCols,
    row = Math.floor(bin / g.binCols);
  const x0 = col * w,
    x1 = ((col + 1) * g.width) / g.binCols,
    y0 = row * h,
    y1 = ((row + 1) * g.height) / g.binRows;
  if (previous) {
    const gain = gainSampler(e, previous, oldScale, newScale, x0, x1, y0, y1);
    if (gain) return gain;
  }
  const top = Math.floor(y0),
    end = Math.ceil(y1),
    rows = new Float64Array(end - top);
  let mass = 0;
  for (let y = top; y < end; y++) {
    mass +=
      (Math.min(y1, y + 1) - Math.max(y0, y)) * (cumulativeAt(e, y, x1) - cumulativeAt(e, y, x0));
    rows[y - top] = mass;
  }
  if (!(mass > 0)) throw Error('Empty birth bin');
  return (out) => {
    const z = e.rng() * mass;
    let iy = 0,
      hi = rows.length - 1;
    while (iy < hi) {
      const mid = (iy + hi) >> 1;
      if (rows[mid] <= z) iy = mid + 1;
      else hi = mid;
    }
    const y = iy + top,
      left = cumulativeAt(e, y, x0),
      right = cumulativeAt(e, y, x1);
    const zx = Math.min(
      left + e.rng() * (right - left),
      right - Number.EPSILON * Math.max(1, Math.abs(right))
    );
    let lo = Math.floor(x0);
    hi = Math.ceil(x1) - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (e.cdf[y * e.width + mid] <= zx) lo = mid + 1;
      else hi = mid;
    }
    out[0] = Math.max(lo, x0) + e.rng() * (Math.min(lo + 1, x1) - Math.max(lo, x0));
    out[1] = Math.max(y, y0) + e.rng() * (Math.min(y + 1, y1) - Math.max(y, y0));
    return out;
  };
}
