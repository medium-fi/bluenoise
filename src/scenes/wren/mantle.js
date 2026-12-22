import { section } from './profile.js';

const { PI, abs, sin, cos, sqrt, max, min, floor } = Math;
const clamp = (x) => max(0, min(1, x));
const fade = (a, b, x) => {
  const s = clamp((x - a) / (b - a));
  return s * s * (3 - 2 * s);
};
const mix = (a, b, t) => a + (b - a) * t;

// One tile per pattern, four variants per tile. From the spine out
// toward the wrist the tapered shaft marks give way to paired spots.
export const mantleTiles = [7, 10, 11, 12];
const bark = [59, 53, 51],
  copper = [172, 112, 68],
  umber = [38, 33, 32],
  oat = [250, 233, 207];
export function paintMantle(data, o, kind, row, u, t, hash) {
  const h = abs(u),
    seed = 4 * kind + row;
  // Follow the barbs back to the point where they join the rachis.
  const q =
    t -
    (0.26 + 0.035 * cos(seed * 2.7) + 0.11 * t) * h * (1 - 0.12 * h) +
    0.017 * sin(4 * t + 3 * u + row) * h;
  const barb = q * (64 + (seed % 7)),
    n = floor(barb) + 3201 * seed + (u > 0 ? 269 : 1897);
  const grit = hash(n) - 0.5,
    nick = hash(n + 167) - 0.5;
  const v = t + grit * 0.092 + 0.019 * sin(9 * u + row + 12 * t);
  const center = 0.052 * sin(10 * t + row) + 0.048 * cos(3 * t + seed);
  const a = abs(u - center + 0.097 * grit);
  const blade = fade(0.37, 0.81, v);
  const width = (0.11 + 0.075 * sin(3.59 * seed) + 0.153 * blade) * (1 - 0.42 * fade(0.91, 1, t));
  const white = 1 - fade(width * 0.55, width + 0.087, a);
  const border = 1 - fade(width + 0.16, width + 0.38, a);
  const vanes = 0.65 + 0.3 * sin(5 * q + row) + 0.19 * cos(13 * q + seed);
  let light = 0,
    dark = 0;
  if (kind < 2) {
    const gap = fade(0.55, 0.79, v + 0.17 * cos(7 * v + row * 3.1));
    light =
      white * (0.25 + 0.682 * blade) * (row === 2 ? 0.53 : 1) * (kind === 0 ? 1 : 0.4 + 0.6 * gap);
    dark = border * (0.56 + 0.33 * blade);
    if (kind === 1) light += 0.205 * fade(0.64, 0.88, h) * fade(0.84, 1, v + 0.1 * u);
  } else {
    const end = v - 0.068 * h + 0.085 * u * cos(row * PI) + 0.029 * cos(4 * u + row);
    const patch = fade(0.74, 0.815, end) * (1 - fade(0.898, 0.95, end));
    const side = fade(0.24, 0.61, u * (row % 2 ? -1 : 1));
    light = (kind === 2 ? 0.78 : 0.64) * patch * (0.77 + 0.21 * cos(u * 3 + row * 2));
    light += 0.66 * side * fade(0.34, 0.52, q) * fade(0.76, 0.64, q);
    light += white * 0.13;
    dark = 0.78 * fade(0.41, 0.59, v);
  }
  const edge = fade(0.68, 0.99, h);
  const base = clamp(0.4 + 0.27 * vanes + 0.17 * sin(row + 2 * u) - 0.295 * dark);
  const fringe = edge * (0.1 + 0.15 * vanes);
  const shaft = (1 - fade(0.005, 0.041, h)) * (0.27 - 0.1 * t);
  const value =
    0.94 + 0.22 * grit + 0.2 * nick + 0.087 * sin(PI * 2 * barb) + 0.05 * sin(117 * q + 29 * u);
  const whitePart = clamp(light + fringe + shaft);
  for (let c = 0; c < 3; c++) {
    const chestnut = mix(bark[c], copper[c], base);
    const ground = mix(chestnut, umber[c], dark);
    data[o + c] = min(255, value * mix(ground, oat[c], whitePart));
  }
  // Frayed tips and missing barbs. The open ends carry separate 3D fibres.
  const fringeEnd = 0.977 + 0.057 * nick - 0.038 * h + 0.027 * grit;
  data[o + 3] =
    t > fringeEnd || h > 0.925 + 0.126 * grit || (hash(n + 819) > 0.939 && h > 0.35 + 0.36 * nick)
      ? 0
      : 255;
}

// Wrap the small contour feathers over the back and the folded wing.
// a is the angle around an elliptical section measured from the midline.
// Coordinates are in the same units as the flight feathers.
export function growMantle({ vertices, colors, uv, indices }, columns, depth) {
  const shoulder = [],
    rump = [];
  let state = 83057;
  const rand = () => (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 4294967296;
  const noise = () => rand() * 2 - 1;
  function grow(xEnd, angle, length, turn, halfWidth, kind) {
    const tile = mantleTiles[kind],
      row = floor(rand() * 4);
    const phase = rand() * 2 * PI,
      bend = 0.045 * noise(),
      sweep = 0.23 + 0.12 * noise();
    const height = rand() * 3.9,
      up = 0.76 + rand() * 0.39;
    const rust = noise() * 0.054 + 0.045,
      tone = rand() * 0.37 + 0.709;
    const lean = 0.08 * noise();
    function point(t, u, free = 0, sample = u, bias = 1) {
      // A gently rounded, asymmetric end. Each feather runs nearly
      // parallel to its neighbours, fanning out slightly at the tip.
      const along =
        t - (0.132 * u * u + 0.066 * u * sin(phase) + 0.013 * cos(7 * u + phase)) * t * t;
      const width = halfWidth * (0.29 + 0.71 * fade(0, 0.58, t)) * (1 - 0.145 * t ** 6);
      const offset = width * u * (1 + lean * u);
      const x = xEnd + length * (1 - along) + sweep * offset;
      const [bottom, top, r] = section((x - 720) / 230);
      // The rump continues over the tail base as the body narrows.
      const back = fade(563, 396, x);
      const H = mix(115 * (top - bottom), 68, back);
      const a =
        angle - turn * (1 - along) + bend * sin(t * PI) + offset / max(68, (230 * r + H) / 2);
      const sa = sin(a),
        ca = cos(a);
      const base = mix(543 - 230 * top, 347 - 0.315 * (x - 398), back) + H * (1 - ca);
      const skin = mix(230 * r, 77, back) * sa;
      const wing = fade(0.32, 1.28, a) * fade(960, 813, x) * fade(397, 521, x);
      const cushion = fade(621, 484, x) * fade(358, 497, x);
      const gap = depth(x, base) - skin;
      const shell = wing * (25 + 0.5 * (gap + sqrt(gap * gap + 81))) + 17 * cushion * sa;
      const slope = fade(0.03, 0.82, t);
      const float = up * (0.8 + height + 0.6 * sin(5 * t + phase));
      const arch = -4.2 + 16.55 * slope + float * t - 1.69 * u * u + free;
      const z = skin + shell + sa * arch + 0.24 * arch * wing;
      const y = base - arch * ca;
      const X = (x - 720) / 230,
        Y = (543 - y) / 230,
        Z = z / 230;
      vertices.push(X, Y, Z);
      // Rotate the free half around the insertion point, keeping the
      // bristles on the same bend as their parent vane.
      const raise = (fade(0.12, 1.11, t) * (9 + height + 1.4 * free)) / 230;
      const rear = fade(819, 431, xEnd);
      const dx = raise * 0.113,
        dy = raise * (ca + 0.14),
        dz = raise * sa;
      shoulder.push(X + dx * (1 - rear), Y + dy * (1 - rear), Z + dz * (1 - rear));
      rump.push(X + dx * rear, Y + dy * rear, Z + dz * rear);
      uv.push(
        (tile + 0.5 + 0.486 * max(-1, min(1, sample))) / columns,
        (row + 0.014 + 0.969 * min(t, free > 0 ? 0.89 : 0.999)) / 4
      );
      const c = tone * (0.72 + 0.32 * slope) * bias;
      colors.push(c * (1 + rust), c * (1 - 0.24 * rust), c * (1 - 0.72 * rust));
    }
    const across = 10,
      steps = 12;
    for (let j = 0; j <= steps; j++)
      for (let i = 0; i <= across; i++) {
        const k = vertices.length / 3;
        point(j / steps, (2 * i) / across - 1);
        if (j < steps && i < across)
          indices.push(k, k + across + 1, k + 1, k + 1, k + across + 1, k + across + 2);
      }
    // Each strip follows a bundle of barbs. Keep UVs just inside
    // the pigmented vane as the free strands curve beyond its outline.
    for (let i = 0; i < 36; i++) {
      const side = i % 2 ? 1 : -1,
        tip = i % 3 !== 0;
      const pos = side * (tip ? rand() * 0.6 : 0.43 + rand() * 0.38);
      const distance = tip ? 0.2 + rand() * 0.207 : 0.2 + rand() * 0.229;
      const start = tip ? 0.962 + 0.215 * rand() - distance : 0.33 + rand() * 0.34;
      const displacement = tip ? 0.095 + rand() * 0.32 : 0.39 + rand() * 0.42;
      const curl = rand() * 4.4 + 0.61,
        angleShift = noise() * 0.087;
      const weight = 0.008 + rand() * 0.019,
        tint = 0.52 + 0.92 * rand();
      const k = vertices.length / 3;
      for (let j = 0; j <= 3; j++) {
        const t = j / 3;
        const q = start + distance * t;
        const u = pos + side * displacement * t + angleShift * sin(PI * t);
        const pigment = pos + side * displacement * 0.83 * t;
        const lift = 0.12 + curl * t * t;
        const w = weight * (1 - 0.95 * t);
        point(q, u - w, lift, pigment - 0.009, tint);
        point(q, u + w, lift, pigment + 0.009, tint);
        if (j) {
          const m = k + j * 2;
          indices.push(m - 2, m, m - 1, m - 1, m, m + 1);
        }
      }
    }
  }
  for (let j = 0; j < 11; j++) {
    const n = j < 7 ? 19 : 16;
    for (let i = 0; i < n; i++) {
      const s = (i + rand() * 0.77 + 0.39 * (j % 2)) / n;
      const start = 409 + 5 * j + 64 * fade(6, 10, j);
      const x = mix(start, 886, s);
      const a = 0.064 + 0.123 * j + 0.076 * noise();
      const neck = fade(726, 920, x);
      const length = (119 + 24 * noise() - 0.42 * j) * (1 - 0.4 * neck);
      const arc = (0.112 + 0.016 * j + 0.042 * noise()) * (0.76 + 0.28 * neck);
      let kind = 0;
      if (j >= 3) kind = 1;
      if ((j === 7 && i % 3 === 1) || j === 8) kind = 2;
      if (j > 8) kind = 3;
      grow(x, a, length, arc, 12.5 + rand() * 6.4, kind);
    }
  }
  // The mantle feathers shorten over the rump and turn onto the tail.
  for (let j = 0; j < 8; j++) {
    for (let i = 0; i < 5; i++) {
      const x = 383 + 14 * i + 4 * j + noise() * 15;
      const a = 0.22 + 0.163 * j + noise() * 0.075;
      grow(x, a, 87 + 21 * noise(), 0.056 + 0.113 * noise(), 11 + 3 * rand(), j < 3 ? 0 : 1);
    }
  }
  return [shoulder, rump];
}
