import * as T from 'three/webgpu';
import { section } from './profile.js';
const { sin, cos, PI, pow, abs, min, max } = Math;
const saturate = (x) => min(1, max(0, x));
const smooth = (x) => {
  x = saturate(x);
  return x * x * (3 - 2 * x);
};
const v = (...args) => new T.Vector3(...args);
const c = (hex) => new T.Color(hex);
const brown = c(0x705443),
  cinnamon = c(0xb48c6e),
  ivory = c(0xfffaed),
  oat = c(0xe2b77f);
function surface(x, a) {
  const [bottom, top, r] = section(x);
  return v(x, 0.5 * (bottom + top - (top - bottom) * cos(a)), r * sin(a));
}
function normal(x, a) {
  const u = surface(x + 0.003, a).sub(surface(x - 0.003, a));
  const b = surface(x, a + 0.002).sub(surface(x, a - 0.002));
  return u.cross(b).normalize();
}
function pigmentation(x, a) {
  const dorsal = smooth((-cos(a) - 0.35) * 4);
  const warmer = 1 - smooth((x + -0.076 + 0.22 * cos(a)) * 1.39);
  return ivory
    .clone()
    .lerp(oat, warmer)
    .lerp(cinnamon, 0.51 * smooth((-x - 0.16) * 1.57))
    .lerp(brown, dorsal);
}
// Synthesise the barb lines along each modeled vane, its pale shaft, dark
// terminal spots and occasional splits. No source photographs or projections.
function barbMap(rand) {
  const N = 128,
    W = 4 * N,
    H = N * 4,
    data = new Uint8Array(W * H * 4);
  for (let j = 0; j < H; j++)
    for (let i = 0; i < W; i++) {
      const variant = i >> 7,
        seed = j >> 7,
        u = ((j % N) + 0.5) / N,
        w = (((i % N) + 0.5) / N) * 2 - 1,
        h = abs(w);
      const index = (j * W + i) * 4;
      // Work in coordinates along each barb. The breast marks are
      // pigmented vane tips, staggered into rows that follow the breastbone.
      const q =
        u -
        h * (0.28 + 0.04 * cos(4 * u + seed)) * (1 - 0.54 * u) +
        0.008 * sin(5 * u - 3 * w + seed);
      const wave = Math.floor(q * 63);
      const grit = sin(wave * 15.37 + seed + Math.sign(w) * 2.76);
      const tooth = 0.019 * grit + 0.016 * sin(q * 257 + w * 6 + seed);
      const shaft = smooth((0.05 - h) * 28) * (1 - u * 0.79);
      const light = 0.81 + 0.19 * grit + 0.16 * sin(q * 397.4) + 0.28 * rand();
      const variable = u + tooth;
      const minute = variant === 1,
        heavy = variant === 2;
      // The mark grows on the outer portion of each barb. Stagger the
      // two sides so the taper is interrupted along the central shaft.
      const splitMark = 0.035 * (seed - 1.5) * Math.sign(w);
      const dx = w - 0.058 * sin(11 * u + seed) - 0.088 * grit;
      const dy =
        (variable - 0.788 + 0.012 * seed - 0.112 * h + splitMark) / (heavy ? 0.292 : 0.214);
      const width = (heavy ? 0.78 : 0.613) * (1 - 0.35 * dy) * (0.94 + 0.079 * cos(seed * 4.17));
      const mark =
        minute || heavy
          ? 1 - smooth((dy * dy + (dx / Math.max(0.06, width)) ** 2 - 0.69) * 1.86)
          : 0;
      let base =
        light * (0.46 + 0.6 * smooth(u * 1.9)) * (1 - (0.985 + 0.014 * grit) * mark) +
        shaft * (0.22 - 0.217 * mark);
      const streak =
        (1 - smooth((h - 0.088 - 0.04 * grit - 0.084 * sin(9 * q + seed)) * 10)) *
        smooth((u - 0.31) * 3.0);
      for (let k = 0; k < 3; k++) {
        let pigment = base * (1 - k * 0.09 * mark);
        if (variant === 3) {
          const margin = smooth((h - 0.46) * 2.9);
          const copper = 0.16 + 0.43 * margin + 0.16 * sin(5 * q + seed * 3);
          pigment =
            light *
            (0.043 + copper * [0.41, 0.239, 0.162][k] + streak * (seed === 2 ? 0.19 : 0.91));
        }
        data[index + k] = min(255, 255 * pow(max(0, pigment), 0.4545));
      }
      const split = grit > 0.954 && h > 0.41 + 0.16 * cos(77 * q);
      data[index + 3] = split || h > 0.915 + 0.06 * grit + 0.028 * sin(33 * q + seed) ? 0 : 255;
    }
  const map = new T.DataTexture(data, W, H);
  map.colorSpace = T.SRGBColorSpace;
  map.generateMipmaps = true;
  map.minFilter = T.LinearMipmapLinearFilter;
  map.magFilter = T.LinearFilter;
  map.anisotropy = 4;
  map.needsUpdate = true;
  return map;
}
function batch(parent, name, mat) {
  let p = [],
    n = [],
    rgb = [],
    uv = [],
    idx = [];
  return {
    vertex(pos, N, col, U = 0, V = 0) {
      const i = p.length / 3;
      p.push(pos.x, pos.y, pos.z);
      n.push(N.x, N.y, N.z);
      rgb.push(col.r, col.g, col.b);
      uv.push(U, V);
      return i;
    },
    quad(i, j, k, l) {
      idx.push(i, j, k, j, l, k);
    },
    finish() {
      const g = new T.BufferGeometry();
      for (const [key, a, size] of [
        ['position', p, 3],
        ['normal', n, 3],
        ['color', rgb, 3],
        ['uv', uv, 2],
      ])
        g.setAttribute(key, new T.Float32BufferAttribute(a, size));
      g.setIndex(idx);
      const m = new T.Mesh(g, mat);
      m.name = name;
      m.castShadow = m.receiveShadow = true;
      parent.add(m);
      p = n = rgb = uv = idx = null;
      return m;
    },
  };
}
export function body(parent) {
  let s = 4029;
  const rand = () => (s = (Math.imul(1664525, s) + 1013904223) >>> 0) / 4294967296,
    noise = () => rand() * 2 - 1;
  const matte = new T.MeshStandardMaterial({ vertexColors: true, roughness: 0.9 });
  const under = batch(parent, 'Breast · contour', matte);
  for (let j = 0; j <= 76; j++) {
    const a = (j / 76) * 2 * PI;
    for (let i = 0; i <= 92; i++) {
      const x = -1.389 + (i / 92) * 2.846;
      const k = under.vertex(
        surface(x, a),
        normal(x, a),
        pigmentation(x, a).multiplyScalar(0.81 + 0.08 * noise())
      );
      if (i * j) under.quad(k - 94, k - 93, k - 1, k);
    }
  }
  under.finish();
  const cover = batch(
    parent,
    'Contour plumage',
    new T.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.94,
      side: T.DoubleSide,
      map: barbMap(rand),
      alphaTest: 0.45,
    })
  );
  const fluff = batch(
    parent,
    'Filoplumes and down',
    new T.MeshStandardMaterial({ vertexColors: true, roughness: 0.91, side: T.DoubleSide })
  );
  function wisp(p, dir, n, b, len, w, lift, C) {
    const curl = (0.026 + 0.18 * len) * noise(),
      twist = noise() * (0.018 + 0.125 * len);
    let prev;
    for (let k = 0; k <= 4; k++) {
      const t = k / 4;
      const center = p
        .clone()
        .addScaledVector(dir, t * len)
        .addScaledVector(n, t * lift + t * (1 - t) * curl * 1.46 + 0.31 * t * t * curl)
        .addScaledVector(b, t * twist * (1 - 0.78 * t) + 0.006 * sin(2 * PI * t));
      const N = n
        .clone()
        .addScaledVector(b, 0.18 * noise())
        .normalize();
      const color = C.clone().multiplyScalar(0.78 + 0.37 * t);
      const j = fluff.vertex(center.clone().addScaledVector(b, -w * (1 - t)), N, color);
      fluff.vertex(center.clone().addScaledVector(b, w * (1 - t)), N, color);
      if (k) fluff.quad(prev, prev + 1, j, j + 1);
      prev = j;
    }
  }
  // Derive each tract's growth direction in surface coordinates. Feather
  // vanes wrap over the chest. Their free ends separate toward the belly.
  // Space spots over the actual 3D surface. Avoid stripes from
  // superposed markings on neighboring, overlapping vanes.
  const marked = [],
    flankSpots = [];
  function plumage(x, a) {
    const nx = normal(x, a),
      p = surface(x, a);
    const belly = cos(a);
    const white = smooth((x + 0.12) * 1.47);
    const bib = smooth((x - 0.75) * 3.42) * smooth((1.52 - x) * 5);
    const scapula = belly < -0.36 + 0.09 * noise() && x < 1.03;
    const scruff = saturate(1 - white + 0.25 * belly);
    const span = (0.184 + 0.035 * noise()) * (1 - 0.365 * bib);
    const flow = (0.115 + 0.036 * noise() + 0.101 * white) * sin(a);
    // Light falls away under the folded wing. Leave a cleaner interval
    // between the cinnamon flank and the spotted breast.
    const shelter = smooth((0.44 - x) * 2.7) * smooth((0.94 - belly) * 2.3);
    const baseColor = pigmentation(x, a).multiplyScalar(
      (1.09 + 0.11 * noise()) * (1 - 0.52 * shelter)
    );
    const center = surface(x - 0.78 * span, a - 0.78 * flow);
    const bibZone = smooth((center.y - 0.61) * 2.6) * smooth((x - 0.72) * 3.6);
    const spacing = 0.153 - 0.061 * bib - 0.014 * white;
    let variant = 0;
    if (scapula) {
      variant = 3;
      baseColor
        .copy(ivory)
        .lerp(oat, 0.16 + rand() * 0.36)
        .multiplyScalar(0.81 + 0.26 * rand());
    } else if (
      x > -0.085 &&
      rand() < 0.25 + white * 0.56 + 0.24 * bib &&
      belly > -0.24 &&
      !marked.some((pt) => pt.distanceToSquared(center) < spacing * spacing)
    ) {
      marked.push(center);
      variant = rand() < bibZone * 0.9 + 0.06 * bib ? 2 : 1;
    }
    const chin = smooth((belly - 0.42) * 2.2);
    if (bibZone > 0.23 && belly > -0.21 && rand() < 0.39 * bibZone) {
      const shade = 0.037 + 0.118 * rand();
      baseColor.multiplyScalar(shade + chin * (0.78 - shade));
    }
    const markedBreast = variant === 2 || variant === 1;
    // Limit the pigment on the steepest throat vanes to the exposed tips.
    // The slant there stretches the marks vertically when seen head on.
    if (variant === 2 && chin > 0.54 && x < 1.28) variant = 1;
    // Smaller spots break up the buff sides of the vent.
    const vent = smooth((-0.43 - x) * 4.7) * smooth((belly - 0.31) * 1.9);
    if (vent > 0) {
      baseColor.lerp(oat, 0.67 * vent);
      if (sin(x * 87 + 5 * cos(8 * a + 9 * x)) > 0.18 && vent > 0.44) variant = 1;
    }
    // Smaller marks continue under the elbow onto the buff sides.
    if (x <= -0.085 && x > -0.525 && belly > 0.12 && belly < 0.98 && !scapula) {
      const fleck = sin(x * 115.24 + cos(a * 7.23) * 7.67);
      if (fleck > 0.02 && !flankSpots.some((pt) => pt.distanceToSquared(center) < 0.129 ** 2)) {
        flankSpots.push(center);
        variant = 1;
      }
    }
    const direct = surface(x - span, a - flow)
      .sub(p)
      .normalize();
    const side = nx.clone().cross(direct).normalize();
    const sideWidth = (0.057 + 0.02 * vent + noise() * 0.009) * (1 - 0.06 * bib),
      lean = noise() * 0.007;
    const underWing = smooth((0.29 - x) * 2.58) * smooth((0.42 - cos(a)) * 3.1);
    const lift =
      (0.044 +
        0.051 * vent +
        0.009 * noise() +
        scruff * 0.014 +
        (variant === 1 || variant === 2 ? 0.014 : 0)) *
      (1 - 0.41 * underWing);
    const row = Math.floor(rand() * 4);
    const cols = 4,
      steps = 8;
    for (let j = 0; j <= steps; j++) {
      const t = j / steps,
        cut = x - t * span,
        y = a - t * flow;
      const N = normal(cut, y);
      const axis = surface(cut, y).addScaledVector(side, lean * sin(t * PI));
      const b = side.clone().addScaledVector(N, -side.dot(N)).normalize();
      for (let i = 0; i <= cols; i++) {
        const d = (i / cols) * 2 - 1;
        const width =
          sideWidth *
          (0.29 + 0.814 * pow(sin(PI * pow(t, 1.22)), 0.64)) *
          (1 - 0.21 * pow(t, 5)) *
          (0.92 + 0.08 * noise());
        const point = axis
          .clone()
          .addScaledVector(b, d * width)
          .addScaledVector(
            N,
            -0.009 + lift * (1.8 * t - 0.86 * t * t) - 0.008 * d * d + 0.002 * noise()
          );
        const k = cover.vertex(
          point,
          N.clone()
            .addScaledVector(b, 0.185 * d)
            .normalize(),
          baseColor,
          (variant + 0.019 + (0.962 * i) / cols) / 4,
          (row + 0.016 + 0.968 * t) / 4
        );
        if (i * j) cover.quad(k - cols - 2, k - 1, k - cols - 1, k);
      }
    }
    // Wisps are genuine swept strips, sparse on the breast and much freer at the vent.
    const num = 9 + Math.floor(scruff * 4 + rand() * 4);
    for (let i = 0; i < num; i++) {
      const r = 0.51 + 0.37 * rand(),
        u = x - span * r,
        y = a - flow * r;
      const N = normal(u, y),
        q = surface(u, y)
          .addScaledVector(side, noise() * sideWidth * 0.82)
          .addScaledVector(N, 0.77 * lift);
      const dir = surface(u - 0.088, y - flow * 0.56)
        .sub(surface(u, y))
        .normalize()
        .addScaledVector(side, 0.12 * noise() + 0.13 * scruff * noise())
        .normalize();
      const tint = baseColor
        .clone()
        .lerp(ivory, 0.079 * rand())
        .multiplyScalar(0.46 + 0.89 * rand());
      if ((markedBreast && rand() < 0.16) || rand() < 0.058) tint.multiplyScalar(0.14);
      wisp(
        q,
        dir,
        N,
        side,
        (0.047 + 0.072 * rand()) * (1 + 0.86 * scruff),
        0.00097 + 0.00186 * rand(),
        (0.011 + 0.021 * rand() + 0.034 * scruff) * (1 - 0.72 * underWing),
        tint
      );
    }
  }
  for (let i = 0; i < 39; i++) {
    const x = -1.09 + i * 0.0668;
    const [l, h, r] = section(x),
      count = Math.round((PI * ((h - l) / 2 + r)) / 0.075);
    for (let j = 0; j < count; j++) {
      const a =
        ((j + rand() * 0.54 + 0.5 * (i % 2)) * 2 * PI) / count +
        0.048 * sin(4 * x + (5 * j) / count);
      plumage(x + 0.024 * noise(), a);
    }
  }
  const contour = cover.finish();
  const underTail = batch(parent, 'Undertail coverts', contour.material);
  const bend = [],
    tilt = [];
  // Free ends turn with the tail. Keep their roots on the rump and
  // ease the first part of each shaft into the bend.
  const turn = new T.Matrix4().makeRotationZ(1.19);
  const hinge = -1.19,
    ease = 0.1;
  // The short, barred undertail coverts grow in staggered arcs. They
  // bridge the warm belly down to the spreading quills and fold with the rump.
  // Use a separate stream so these feathers don't change the rest of the coat.
  let state = 107;
  const jitter = () => (state = (Math.imul(1664525, state) + 1013904223) >>> 0) / 4294967296;
  for (let band = -1; band < 5; band++) {
    const count = 10 + band;
    for (let j = 0; j < count; j++) {
      const s = ((j + 0.41 + 0.19 * (band % 2) + 0.23 * (jitter() - 0.5)) / count) * 2 - 1;
      const a = s * 0.95,
        x = -0.94 + band * 0.082 + 0.045 * jitter();
      const span = (0.594 - 0.067 * band) * (1 - 0.19 * s * s) + 0.115 * jitter();
      const half = 0.057 + 0.021 * jitter(),
        row = Math.floor(jitter() * 4);
      const buff = oat.clone().lerp(ivory, 0.12 + 0.43 * jitter());
      const dark = c(0x342820).lerp(brown, 0.55 * jitter());
      const phase = 6.28 * jitter();
      const shaft = v(-1, 1.13 - 0.34 * s * s, 0.18 * s + 0.27);
      const sweep = shaft.clone().applyMatrix4(turn).sub(shaft);
      for (let k = 0; k <= 18; k++) {
        const t = k / 18,
          cut = x - span * t;
        const pos = Math.max(cut, hinge);
        const N = normal(pos, a);
        const axis = surface(pos, a);
        const beyond = pos - cut;
        axis.z += s * 0.132 * t;
        axis.addScaledVector(shaft, beyond);
        // Integrate a linear ramp in slope so the bend starts tangent to the rump.
        const length = beyond < ease ? beyond ** 2 / (2 * ease) : beyond - ease / 2;
        const offset = sweep.clone().multiplyScalar(length);
        const weight = smooth(beyond / ease);
        offset.z = -beyond * (0.27 + 0.3 * s);
        const across = v(0, sin(a) * 0.44, cos(a)).normalize();
        for (let i = 0; i <= 6; i++) {
          const u = i / 3 - 1;
          const width = half * pow(max(0.0001, sin(PI * pow(t, 1.44))), 0.42);
          const point = axis
            .clone()
            .addScaledVector(across, u * width)
            .addScaledVector(N, -0.012 + (0.097 + 0.012 * band) * smooth(t * 1.47) - 0.017 * u * u);
          const bar = t - abs(u) * 0.082 + 0.029 * sin(phase + u * 5) + 0.027 * jitter();
          const pigment = smooth((bar - 0.59) * 17) * smooth((0.896 - bar) * 16);
          const hue = buff
            .clone()
            .lerp(dark, pigment)
            .multiplyScalar((0.25 + 0.29 * jitter() + 0.32 * t) * (1 - 0.24 * abs(u)));
          const n = N.clone()
            .addScaledVector(across, u * 0.24)
            .normalize();
          bend.push(offset.x, offset.y, offset.z);
          const delta = n.clone().applyMatrix4(turn).sub(n).multiplyScalar(weight);
          tilt.push(delta.x, delta.y, delta.z);
          const index = underTail.vertex(
            point,
            n,
            hue,
            (0.023 + (0.954 * i) / 6) / 4,
            (row + 0.02 + 0.96 * t) / 4
          );
          if (i * k) underTail.quad(index - 8, index - 1, index - 7, index);
        }
      }
    }
  }
  const coverts = underTail.finish();
  // Loose plumulaceous ends start under the folded wing and curve out
  // over the thigh. Bundles share a bend but fray in different directions.
  for (const flank of [-1, 1])
    for (let j = 0; j < 136; j++) {
      const x = -0.64 + 1.06 * rand(),
        a = flank * (0.08 + 1.17 * rand());
      const normal0 = normal(x, a);
      const dir = surface(x - 0.14, a - 0.21 * flank)
        .sub(surface(x, a))
        .normalize();
      dir.y -= 0.04 + 0.4 * rand();
      dir.normalize();
      const b = normal0.clone().cross(dir).normalize();
      const anchor = surface(x, a).addScaledVector(normal0, 0.019);
      const length = (0.106 + 0.235 * rand()) * (1 - 0.49 * smooth((x + 0.22) * 1.67));
      const loose = 0.049 + 0.118 * rand();
      const hue = pigmentation(x, a).lerp(rand() < 0.49 ? brown : ivory, 0.55 + 0.44 * rand());
      for (let i = 0; i < 8; i++) {
        const p = anchor.clone().addScaledVector(b, noise() * 0.032);
        const axis = dir.clone().addScaledVector(b, noise() * 0.12);
        wisp(
          p,
          axis,
          normal0,
          b,
          length * (1 + 0.27 * noise()),
          0.00114 + 0.00136 * rand(),
          loose * (0.66 + 0.58 * rand()),
          hue.clone().multiplyScalar(0.44 + 0.87 * rand())
        );
      }
    }
  // A narrow fringe of elongated barbs follows the anterior fold of
  // the wing, from the side of the neck down to the cinnamon flank.
  for (const sign of [-1, 1])
    for (let j = 0; j < 238; j++) {
      const x = 0.31 + 0.67 * rand();
      const a = sign * (1.39 + (0.74 * (x - 0.31)) / 0.67 + 0.56 * noise());
      const N = normal(x, a),
        p = surface(x, a).addScaledVector(N, 0.026);
      const dir = surface(x - 0.12, a - sign * 0.128)
        .sub(surface(x, a))
        .normalize();
      const cross = N.clone().cross(dir).normalize();
      const shade = rand();
      const hue = (shade < 0.33 ? brown : shade < 0.46 ? oat : ivory).clone();
      const len = 0.091 + rand() * 0.15;
      const arc = 0.042 + 0.053 * rand();
      for (let h = 0; h < 6; h++) {
        const start = p.clone().addScaledVector(cross, noise() * 0.022);
        wisp(
          start,
          dir.clone().addScaledVector(cross, noise() * 0.084),
          N,
          cross,
          len * (0.88 + 0.23 * rand()),
          0.0011 + 0.00135 * rand(),
          arc + 0.019 * noise(),
          hue.clone().multiplyScalar(0.54 + 0.6 * rand())
        );
      }
    }
  // Feathered tibiae overlap the articulated leg meshes at the hocks.
  for (const side of [1, -1]) {
    const root = side === 1 ? v(-0.4, 0.09, 0.215) : v(0.22, 0.07, -0.215);
    const end = side === 1 ? v(-0.535, -0.447, 0.205) : v(0.376, -0.218, -0.19);
    const axis = end.clone().sub(root),
      axisN = axis.clone().normalize(),
      z = v(0, 0, 1),
      x = z.clone().cross(axisN).normalize();
    const tube = batch(parent, 'Tibial tract', matte);
    for (let j = 0; j <= 16; j++)
      for (let i = 0; i <= 30; i++) {
        const a = (2 * PI * i) / 30,
          t = j / 16;
        const N = x.clone().multiplyScalar(cos(a)).addScaledVector(z, sin(a)).normalize();
        const p = root
          .clone()
          .addScaledVector(axis, t)
          .addScaledVector(N, 0.032 + 0.144 * (1 - t * t) ** 1.61);
        const shade = brown.clone().lerp(oat, 0.49 + 0.26 * noise() - 0.34 * t);
        const k = tube.vertex(p, N, shade);
        if (i * j) tube.quad(k - 32, k - 31, k - 1, k);
        if (t < (side === 1 ? 0.89 : 0.67))
          wisp(
            p,
            axisN.clone().addScaledVector(x, 0.185 * noise()),
            N,
            x.clone().multiplyScalar(-sin(a)).addScaledVector(z, cos(a)),
            0.058 + rand() * 0.092,
            0.001 + rand() * 0.003,
            0.035 * noise() - 0.018,
            shade
          );
      }
    const m = tube.finish();
    m.material.side = T.DoubleSide;
  }
  // Small groups of loose, tapering barbs bridge the neck and the
  // breast. Their direction follows the change of slope under the jaw.
  const umber = c(0x2e211a),
    pale = c(0xe9d4ae);
  for (const side of [-1, 1]) {
    for (let j = 0; j < 215; j++) {
      const x = 0.72 + 0.51 * rand();
      const a = side * (0.22 + 1.74 * rand());
      const N = normal(x, a);
      const dir = surface(x - 0.098, a - side * 0.16)
        .sub(surface(x, a))
        .normalize();
      const b = N.clone().cross(dir).normalize();
      const source = surface(x, a).addScaledVector(N, 0.031);
      const shade = rand(),
        dark = shade < (x > 1 ? 0.33 : 0.14);
      const C = dark ? umber : shade < 0.41 ? brown : shade < 0.57 ? pale : ivory;
      const length = (0.062 + 0.088 * rand()) * (dark ? 0.87 : 1);
      const curl = 0.023 + 0.034 * rand();
      for (let i = 0; i < 6; i++) {
        const p = source.clone().addScaledVector(b, 0.014 * noise());
        wisp(
          p,
          dir.clone().addScaledVector(b, 0.16 * noise()),
          N,
          b,
          length * (0.9 + noise() * 0.23),
          0.00137 + 0.0016 * rand(),
          curl + 0.013 * noise(),
          C.clone().multiplyScalar(0.61 + 0.64 * rand())
        );
      }
    }
  }
  // The longest tufts at the shoulder cover the changing seam under
  // the cheek when the head pivots. A few pale strands trail the wing.
  for (const side of [-1, 1]) {
    for (let j = 0; j < 182; j++) {
      const chest = j < 115;
      const x = chest ? 0.73 + 0.361 * rand() : -0.59 + 0.82 * rand();
      const a = side * (chest ? 1.41 + 0.67 * rand() : 0.36 + 0.74 * rand());
      const N = normal(x, a),
        dir = surface(x - 0.164, a - side * (chest ? 0.295 : 0.12))
          .sub(surface(x, a))
          .normalize();
      const b = N.clone().cross(dir).normalize();
      const q = surface(x, a).addScaledVector(N, chest ? 0.046 : 0.039);
      const r = rand(),
        C = r < 0.22 ? umber : r < 0.47 ? brown : r < 0.58 ? pale : ivory;
      const L = (0.089 + 0.106 * rand()) * (chest ? 1 : 1.47);
      const rise = chest ? 0.052 + 0.041 * rand() : 0.075 + 0.077 * rand();
      for (let i = 0; i < (chest ? 7 : 4); i++) {
        wisp(
          q.clone().addScaledVector(b, noise() * 0.019),
          dir.clone().addScaledVector(b, noise() * 0.112),
          N,
          b,
          L * (0.86 + 0.27 * rand()),
          0.0011 + 0.0011 * rand(),
          rise + 0.014 * noise(),
          C.clone().multiplyScalar(0.58 + 0.63 * rand())
        );
      }
    }
  }
  fluff.finish();
  return { coverts, bend: new Float32Array(bend), tilt: new T.Float32BufferAttribute(tilt, 3) };
}
