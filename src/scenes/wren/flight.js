import * as THREE from 'three/webgpu';
import { rows } from './profile.js';
import { paintMantle, growMantle, mantleTiles } from './mantle.js';

const { sin, cos, PI, abs, pow, sqrt, min, max, floor } = Math;
const sat = (x) => max(0, min(1, x));
const mix = (a, b, t) => a + (b - a) * t;
const smooth = (lo, hi, v) => {
  const t = sat((v - lo) / (hi - lo));
  return t * t * (3 - 2 * t);
};
const fan = 0,
  rump = 1,
  primary = 2,
  secondary = 3,
  tertial = 4,
  greater = 5,
  alula = 6,
  lesser = 7;
const columns = 13;
const fanColumns = [0, 8, 9];

// Each rectrix has its own pair of vanes. Landmarks are measured
// back from its worn tip, so bars follow the feather as the fan folds.
function markingPlan(rank, hash) {
  const index = rank % 6;
  const length = [554, 551, 520, 470, 400, 314][index];
  let key = 7453 + rank * 333;
  const rnd = () => hash(++key);
  const land = [];
  let d = 0.008 + rnd() * 0.024;
  const bias = rnd();
  while (d < 1.12) {
    const span = ((38 + 18 * rnd()) / length) * (1.12 - 0.34 * d);
    const skew = (rnd() - 0.47) * span;
    const pale = 0.365 + 0.417 * rnd() + 0.093 * (index >= 3) + 0.055 * bias;
    const mark = (side) => ({
      at: 1 - d + skew * side * 0.49,
      width: span * (0.125 + 0.127 * rnd()),
      angle: span * (rnd() * 0.4 - 0.06),
      mottling: rnd() * 6.28,
      strength: (0.76 + 0.42 * rnd()) * pale,
      // Some bars stop short of the shaft.
      broken: rnd() < 0.24 ? 0.3 + 0.49 * rnd() : 0,
    });
    land.push([mark(1), mark(-1)]);
    d += span;
  }
  return land;
}

function tailPigment(plan, rank, u, a, barb, grain) {
  const r = abs(u),
    side = u > 0 ? 1 : 0;
  let light = 0;
  for (const pair of plan) {
    const b = pair[side];
    const dt = a - b.at;
    if (abs(dt) > 0.115) continue;
    const edge = dt - b.angle * r + 0.005 * sin(7 * r + b.mottling) + 0.008 * grain;
    const width = b.width * (0.81 + 0.5 * r + 0.12 * sin(11 * u + b.mottling));
    const broken = b.broken ? smooth(b.broken - 0.19, b.broken + 0.13, r) : 1;
    const mark = 1 - smooth(0.55, 1.32, abs(edge) / width);
    light = max(light, mark * broken * b.strength);
  }
  const exposure = smooth(0.11, 0.89, a);
  const tip = smooth(0.931, 0.989, a - 0.023 * sin(4 * u + rank));
  const warm = 0.15 + 0.22 * (u < 0) + 0.19 * sin(20 * a + rank) + 0.18 * cos(10 * u + rank);
  const cream =
    light * (1.02 + 0.66 * exposure) * (0.85 + 0.15 * cos(barb * 0.7)) +
    0.56 * tip +
    0.184 * smooth(0.78, 0.99, r) +
    0.06 * (1 - exposure);
  return [warm, cream];
}

// The pattern follows individual barbs, each inclined towards the tip of
// the feather. The paired vanes have independent edges, wear and barring.
async function plumage(progress) {
  const w = 128,
    h = 384,
    width = columns * w,
    height = 4 * h;
  const data = new Uint8Array(width * height * 4);
  const base = [
    [32, 29, 28],
    [46, 37, 30],
    [44, 41, 39],
    [47, 42, 39],
    [67, 50, 42],
    [52, 45, 40],
    [44, 38, 34],
    [65, 53, 45],
  ];
  const gold = [
    [125, 97, 74],
    [137, 105, 77],
    [119, 93, 71],
    [128, 103, 79],
    [159, 107, 68],
    [146, 107, 78],
    [109, 88, 71],
    [134, 99, 70],
  ];
  function hash(n) {
    n = Math.imul(n ^ (n >>> 16), 0x45d9f3b);
    n = Math.imul(n ^ (n >>> 16), 0x45d9f3b);
    return ((n ^ (n >>> 16)) >>> 0) / 4294967296;
  }
  const plans = Array.from({ length: 12 }, (_, rank) => markingPlan(rank, hash));
  for (let tile = 0; tile < columns; tile++) {
    const fanTile = fanColumns.indexOf(tile);
    const mantleIndex = mantleTiles.indexOf(tile);
    const k = fanTile >= 0 ? fan : mantleIndex >= 0 ? lesser : tile;
    const step = [0.061, 0.134, 0.042, 0.061, 0.102, 0.155, 0.098, 0.171][k];
    const count = [239, 115, 228, 186, 164, 102, 124, 82][k];
    for (let v = 0; v < 4; v++)
      for (let j = 0; j < h; j++)
        for (let i = 0; i < w; i++) {
          const o = 4 * (i + tile * w + (j + v * h) * width);
          const u = ((i + 0.5) * 2) / w - 1,
            r = abs(u),
            t = (j + 0.5) / h;
          if (mantleIndex >= 0) {
            paintMantle(data, o, mantleIndex, v, u, t, hash);
            continue;
          }
          const barb =
            (t - step * r * (1.21 + 0.52 * t - 0.32 * r) * (0.95 + 0.085 * sin(24 * t + v + u))) *
            count;
          const rank = fanTile * 4 + v;
          const id = floor(barb) + (k === fan ? rank : v) * 1701 + (u > 0 ? 2013 : 0);
          const grit = hash(id + 155),
            fleck = hash(id + 27);
          const a = t + ((grit - 0.5) * 3) / count + 0.003 * sin(52 * u + id * 0.3);
          const shaft = 1 - smooth(0.006, 0.036 - 0.016 * t, r);
          const rim = smooth(0.72, 0.98, r);
          let warm = 0.12 + 0.23 * rim,
            cream = 0;
          if (k === fan) {
            [warm, cream] = tailPigment(plans[rank], rank, u, a, barb, grit - 0.5);
          } else if (k === rump) {
            const stripe = cos((a - 0.118 * r) * 22 + v + 0.36 * sin(17 * a + v));
            warm = 0.33 + 0.38 * stripe + 0.23 * u + 0.093 * grit;
            cream =
              0.47 * smooth(0.49, 0.98, stripe) * smooth(0.11, 0.7, r) +
              0.37 * smooth(0.225, 0.02, r) * smooth(0.35, 0.9, a) +
              0.3 * smooth(0.84, 0.98, a - 0.08 * u) +
              0.187 * rim;
          } else if (k === primary || k === secondary) {
            const ripple = 0.07 * sin(t * 33 + v) + 0.046 * sin(19 * u + v);
            const b = a * (k === primary ? 12.2 : 8.4) + v * 0.15 - 0.27 * r + ripple + 0.147 * u;
            warm += 0.29 * smooth(0.32, 0.86, r) + 0.25 * sin(15 * t + v);
            cream =
              smooth(0.05, 0.68, cos(2 * PI * b)) *
              smooth(0.026, 0.435, r) *
              (1.04 + 0.16 * (u > 0));
            cream += 0.25 * rim + 0.52 * smooth(0.92, 0.98, a);
          } else if (k === tertial) {
            warm += 0.21 * (u < 0) + 0.23 * sin(18 * a + v) + 0.11 * (1 - r);
            cream =
              0.49 * smooth(0.85, 0.99, r) +
              0.65 * smooth(0.82, 0.97, a - 0.08 * u) +
              0.86 *
                smooth(0.09, 0.73, cos(48 * a + v + 1.27 * u - 0.55 * r + 0.23 * sin(8 * u))) *
                smooth(0.02, 0.35, r);
          } else if (k === greater) {
            warm += 0.29 - 0.16 * u + 0.27 * cos(a * 17 + v) - 0.4 * smooth(0.51, 0.78, a);
            cream =
              (0.51 + 0.36 * cos(1.51 * v + u)) *
                smooth(0.82, 0.9, a - 0.15 * r + 0.025 * sin(7 * u + v)) *
                smooth(1.003, 0.951, a) +
              0.118 * rim;
            cream +=
              0.86 *
              smooth(0.21, 0.76, cos(33 * a - 1.15 * r + 2 * v + 1.64 * u)) *
              smooth(0.11, 0.53, r) *
              smooth(0.85, 0.73, a);
            cream += smooth(0.82, 0.99, cos(a * 14 + v - u)) * smooth(0.37, 0.86, -u) * 0.82;
          } else if (k === alula) {
            warm += 0.19 * cos(15 * t + v);
            cream =
              0.76 * smooth(0.45, 0.69, u + 0.13 * sin(t * 12)) +
              0.96 * smooth(0.84, 0.95, a) +
              0.8 * smooth(0.86, 0.98, cos(16 * a + v)) * smooth(0.28, 0.76, -u);
          }
          const l =
            0.72 +
            0.47 * grit +
            0.24 * (fleck - 0.5) +
            0.177 * cos(2 * PI * barb) +
            0.083 * sin(0.7 * j + 1.1 * i + v);
          for (let m = 0; m < 3; m++) {
            const body = mix(base[k][m], gold[k][m], sat(warm));
            const c = mix(body, [255, 245, 221][m], sat(cream));
            const fade = k === fan ? 0.83 : 1;
            data[o + m] = min(
              255,
              (1 + (l - 1) * fade) * mix(c, 224 - 23 * m, shaft * (k === fan ? 0.62 : 0.46))
            );
          }
          const tear = 0.996 - 0.146 * pow(fleck, 4) - 0.1 * smooth(0.79, 0.98, a) * grit;
          const split = hash(id + 613) > (k === fan ? 0.974 : 0.95) && r > 0.35 + 0.39 * grit;
          data[o + 3] = r > tear || split ? 0 : 255;
        }
    await progress?.((tile + 1) / columns);
  }
  const map = new THREE.DataTexture(data, width, height);
  map.colorSpace = THREE.SRGBColorSpace;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.magFilter = THREE.LinearFilter;
  map.anisotropy = 4;
  map.generateMipmaps = true;
  map.needsUpdate = true;
  return map;
}

// Depth of the folded wing. The long blades continue smoothly beyond
// the rump where the contour of the body falls away.
function depth(px, py) {
  const x = (px - 720) / 230,
    y = (543 - py) / 230;
  let i = 1;
  while (i < rows.length - 1 && x > rows[i][0]) i++;
  const a = rows[i - 1],
    b = rows[i],
    t = sat((x - a[0]) / (b[0] - a[0]));
  const low = mix(a[1], b[1], t),
    high = mix(a[2], b[2], t),
    w = mix(a[3], b[3], t);
  const h = (2 * y - low - high) / (high - low + 0.09);
  const base = 230 * w * sqrt(max(0.04, 1 - h * h));
  const extension = 6 + 129 * sat((px - 340) / 300) + 9 * smooth(385, 483, py);
  const d = base - extension;
  const support = extension + 0.5 * (d + sqrt(d * d + 180));
  return mix(base, support, (1 - smooth(692, 791, px)) * smooth(334, 428, py));
}

export async function flight(parent, progress) {
  const mat = new THREE.MeshStandardMaterial({
    map: await plumage(progress),
    side: THREE.DoubleSide,
    alphaTest: 0.47,
    vertexColors: true,
    roughness: 0.92,
  });
  let seed = 617;
  const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) | 0) >>> 0) / 4294967296;
  const mirror = new THREE.Group();
  mirror.scale.z = -1;
  parent.add(mirror);
  let folded = [],
    vertices = [],
    colors = [],
    uv = [],
    indices = [];
  // Merge a tract around its joint and share the mesh with the opposite side.
  function pair(name, x, y, z, ruffles = []) {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
    geom.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    geom.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    geom.setIndex(indices);
    geom.computeVertexNormals();
    if (folded.length) {
      // Share each shape key across the two sides of a tract. Normals
      // follow the changing camber when the inner vanes roll together.
      geom.morphTargetsRelative = true;
      geom.morphAttributes = { position: [], normal: [] };
      for (const shape of [folded, ...ruffles]) {
        const foldedShape = new THREE.BufferGeometry();
        foldedShape.setIndex(geom.index);
        foldedShape.setAttribute('position', new THREE.Float32BufferAttribute(shape, 3));
        foldedShape.computeVertexNormals();
        for (const key of ['position', 'normal']) {
          const a = foldedShape.attributes[key];
          const b = geom.attributes[key];
          for (let j = 0; j < a.array.length; j++) a.array[j] -= b.array[j];
          geom.morphAttributes[key].push(a);
        }
      }
      folded = [];
    }
    const mesh = new THREE.Mesh(geom, mat);
    mesh.position.set((x - 720) / 230, (543 - y) / 230, z / 230);
    geom.translate(-mesh.position.x, -mesh.position.y, -mesh.position.z);
    mesh.name = name;
    mesh.receiveShadow = mesh.castShadow = true;
    const far = mesh.clone();
    if (name === 'Rectrices') {
      // Share geometry and animation data. The other six feathers of
      // the fan need a different set of texture coordinates.
      const left = new THREE.BufferGeometry();
      left.setIndex(geom.index);
      for (const [name, attrib] of Object.entries(geom.attributes)) left.setAttribute(name, attrib);
      left.morphTargetsRelative = geom.morphTargetsRelative;
      left.morphAttributes = geom.morphAttributes;
      const other = geom.attributes.uv.clone();
      for (let n = 0; n < other.count; n++) {
        const x = other.getX(n) * columns,
          y = other.getY(n) * 4;
        const col = fanColumns.indexOf(floor(x));
        if (col < 0) continue;
        const tile = col * 4 + floor(y) + 6;
        other.setXY(
          n,
          (fanColumns[floor(tile / 4)] + x - floor(x)) / columns,
          ((tile % 4) + y - floor(y)) / 4
        );
      }
      left.setAttribute('uv', other);
      far.geometry = left;
    }
    parent.add(mesh);
    mirror.add(far);
    vertices = [];
    colors = [];
    uv = [];
    indices = [];
    return [mesh, far];
  }

  // A swept, cambered vane. Widths are measured normal to the bent shaft.
  function feather(
    kind,
    x0,
    y0,
    x1,
    y1,
    half,
    bow,
    lift,
    rootZ = 0,
    tipZ = 0,
    rank = 0,
    bridge = false
  ) {
    const tail = kind <= rump;
    const n = kind === fan ? 124 : kind <= tertial ? 72 : 36,
      across = kind === fan ? 24 : 14;
    const v = floor(random() * 4),
      r = random() * 6.28;
    const asym = 0.094 + random() * 0.14;
    const shade = (0.8 + 0.35 * random()) * (kind === fan ? 1.13 : 1);
    const column = kind === fan ? fanColumns[floor(rank / 4)] : kind;
    const row = kind === fan ? rank % 4 : v;
    const dx = x1 - x0,
      dy = y1 - y0;
    const sharp = kind === primary || kind === tertial;
    function vertex(t, u, fringe = 0) {
      const a = PI * t,
        arch = bow + (kind === fan ? (0.5 - t) * 132 : 0);
      const cy = y0 + t * dy + sin(a) * arch;
      const slope = dy + PI * cos(a) * arch - (kind === fan ? 132 * sin(a) : 0);
      const len = sqrt(dx * dx + slope * slope);
      const f = pow(t, sharp ? 0.81 : 1.2);
      const profile = pow(max(0.0003, 4 * f * (1 - f)), kind === fan ? 0.29 : sharp ? 0.77 : 0.51);
      const cut = 1 - 0.12 * pow(max(0, sin(t * 67 + r + u * 3)), 22) * pow(abs(u), 6);
      const spread = u * half * profile * (1 + asym * u) * cut * (1 + 0.036 * sin(32 * t + u + r));
      // More exposed tail vanes are abraded at the ends. The fringe
      // turns along the shaft as the barbs converge at the tip.
      const wear =
        kind === rump
          ? smooth(0.7, 0.98, t) *
            (0.4 * sin(16 * u + r) + 0.26 * sin(26 * u + 3 * r) - 0.44 * abs(u)) *
            half
          : kind === fan
            ? smooth(0.867, 0.99, t) *
              (0.124 * sin(14 * u + r) + 0.097 * sin(49 * u + 3 * r) - 0.288 * abs(u)) *
              half
            : 0;
      // The central pair lap one another at the midline. The outer
      // vanes roll over the flanks as they open away from the spine.
      const rollZ = kind === fan ? 0.88 - 0.087 * rank : 0;
      const acrossBody = spread * sqrt(1 - rollZ * rollZ);
      const x = x0 + dx * t + (slope / len) * acrossBody + ((fringe + wear) * dx) / len;
      const y = cy - (dx / len) * acrossBody + ((fringe + wear) * slope) / len;
      const camber = half * profile * (0.106 - 0.17 * u * u + 0.043 * cos(t * 12 + r) * u);
      let z;
      if (kind === fan) z = mix(rootZ, tipZ, t) + 0.57 * lift * sin(a) + camber + rollZ * spread;
      else if (tail) z = mix(rootZ, tipZ, t) + lift * sin(a) + camber + 0.156 * spread;
      else z = depth(x, y) + mix(rootZ, lift, smooth(0, 0.53, t)) + camber - spread * 0.21;
      // Fold the pointed wing tips back against the keel, and tuck
      // the elbow fringe into the rounded breast.
      if (!tail) {
        const tuck = smooth(640, 824, x) * smooth(308, 436, y);
        z -= 12 * tuck + 10 * smooth(532, 361, x);
      }
      z +=
        (kind === fan ? 0.86 : 0.34) * profile * max(0, 1 - abs(u) * 6) +
        0.45 * sin(t * 20 + r + u * 3) +
        fringe * 0.064;
      vertices.push((x - 720) / 230, (543 - y) / 230, z / 230);
      if (tail) {
        const rectrix = kind === fan;
        const endX = rectrix ? 58 + rank * 7 : x1 + 11;
        const endY = rectrix ? 84 + rank * 16 : mix(y1, 318 + rank * 6, 0.75);
        const roll = rectrix ? 0.42 : 0.36;
        const xClosed = mix(x0, endX, t) - spread * 0.48 * roll - (fringe + wear) * 0.86;
        const yClosed =
          mix(y0, endY, t) +
          sin(a) * (rectrix ? 11 : 3) +
          spread * 0.8 * roll -
          (fringe + wear) * 0.53;
        const zClosed =
          mix(rootZ, rectrix ? 7 + 14 * rank : tipZ * 0.88, t) +
          lift * sin(a) +
          camber +
          spread * 0.75;
        if (bridge) {
          const fall = 0.53 * t + 0.47 * t * t;
          folded.push(
            (x + 23 * fall - 720) / 230,
            (543 - y - (161 - 61 * rank) * fall - 13 * sin(a)) / 230,
            z / 230
          );
        } else folded.push((xClosed - 720) / 230, (543 - yClosed) / 230, zClosed / 230);
      }
      uv.push(
        (column +
          0.5 +
          0.492 *
            max(fringe && kind !== fan ? -0.854 : -1, min(fringe && kind !== fan ? 0.854 : 1, u))) /
          columns,
        (row + 0.004 + 0.992 * t) / 4
      );
      const b = shade * (0.56 + 0.43 * smooth(0.1, 0.67, t) + 0.12 * (1 - abs(u)));
      colors.push(b, b, b);
    }
    const first = vertices.length / 3;
    for (let j = 0; j <= n; j++)
      for (let i = 0; i <= across; i++) {
        const a = first + j * (across + 1) + i;
        vertex(j / n, (2 * i) / across - 1);
        if (i < across && j < n)
          indices.push(a, a + across + 1, a + 1, a + 1, a + across + 1, a + across + 2);
      }
    for (let j = 0; j < n; j++) {
      const a = vertices.length / 3,
        s = random() > 0.5 ? 1 : -1;
      const t =
          (kind === fan || kind === greater || kind === rump) && j % 2 === 0
            ? 0.91 + 0.082 * random()
            : 0.13 + 0.846 * random(),
        d = 0.004 + random() * 0.012;
      const fringe =
        half *
        (0.16 + 0.78 * random()) *
        (kind === fan ? 0.91 : kind === greater || kind === rump ? 1.16 : 0.68);
      vertex(t, s * 0.77);
      vertex(min(0.998, t + d), s * 0.82);
      vertex(min(0.999, t + 2 * d), s * (1.05 + 0.2 * random()), fringe);
      if (s > 0) indices.push(a, a + 1, a + 2);
      else indices.push(a + 1, a, a + 2);
    }
  }
  const rectrices = [
    [62, 62, 12],
    [49, 104, 46],
    [68, 154, 68],
    [87, 218, 92],
    [134, 277, 111],
    [216, 346, 124],
  ];
  rectrices.forEach(([x, y, z], i) =>
    feather(fan, 523 - i * 5, 393 + i * 10, x, y, 39 + i, 20 - i * 2, 7 + i * 2, 5 + i * 5, z, i)
  );
  for (let i = 0; i < 13; i++) {
    const t = i / 12;
    feather(
      rump,
      557,
      386 + t * 57,
      307 + 91 * t + 54 * random(),
      347 + 115 * t + 24 * random(),
      20,
      -8 + 14 * random(),
      19,
      38 + t * 23,
      81 - 39 * t,
      i
    );
  }
  const tail = pair('Rectrices', 517, 400, 0);

  // Coverts anchored in the back overlap the changing tail root.
  // Their free edges bend down across the rectrices when the fan closes.
  for (let i = 0; i < 24; i++) {
    const r = i / 23;
    const shift = 16 * random();
    feather(
      rump,
      599 + 17 * random(),
      320 + r * 111 + shift,
      326 + 46 * r + 68 * random(),
      332 + 112 * r + shift,
      10 + 6 * random(),
      -6 + 14 * random(),
      19,
      22 + 67 * r,
      22 + 69 * r,
      r,
      true
    );
  }
  const bridge = pair('Upper tail coverts', 517, 400, 0);
  const primaries = [
    [344, 585],
    [355, 597],
    [353, 577],
    [363, 568],
    [377, 559],
    [391, 548],
    [402, 531],
    [415, 516],
    [429, 504],
    [466, 477],
  ];
  primaries.forEach(([x, y], i) =>
    feather(
      primary,
      772 - 6 * i,
      421 - 7 * i,
      x,
      y,
      18 + random() * 4,
      16 - 2.1 * i,
      13 + i * 1.02,
      2
    )
  );
  for (let i = 0; i < 9; i++) {
    const t = i / 8;
    feather(
      secondary,
      795 - 15 * t,
      404 - 66 * t,
      402 + 140 * t,
      549 - 105 * t,
      21,
      -6 - 13 * t,
      21 + 6 * t,
      3
    );
  }
  const blades = pair('Remiges', 764, 382, 104);
  for (let i = 0; i < 5; i++) {
    feather(
      tertial,
      747 - i * 10,
      336 - i * 4,
      401 + 25 * i,
      545 - i * 27,
      20.5 + 4 * random(),
      -20 - i * 1.6,
      27 + i * 1.34,
      3
    );
  }
  for (let i = 0; i < 11; i++) {
    const t = i / 10;
    feather(
      greater,
      764 + 64 * t,
      337 + 28 * t,
      491 + 218 * t + 9 * sin(3.1 * i + 0.7),
      404 + 26 * t + 23 * random() + 12 * sin(3.7 * i),
      15 + 5 * random(),
      -5,
      36 + 2.4 * t + 1.74 * cos(i * 2.6),
      1
    );
  }
  for (let i = 0; i < 3; i++)
    feather(alula, 857 - i * 3, 388 - i * 8, 703 + i * 21, 456 - i * 14, 16, 1, 42 + i * 2, 1);
  const coverts = pair('Greater coverts and alula', 809, 354, 96);
  const ruffles = growMantle({ vertices, colors, uv, indices }, columns, depth);
  // The trailing scapulars ride the same moving surface as the rump.
  // Include the neighbouring lesser coverts in this continuous bend.
  for (let i = 0; i < vertices.length; i += 3) {
    const k = smooth(0, 1, (-0.58 - vertices[i]) / 0.86);
    // Beyond the trunk the tips continue down over the rotating rectrices.
    const drop = smooth(-1.06, -1.65, vertices[i]);
    folded.push(
      vertices[i] - 0.079 * k + 0.045 * drop,
      vertices[i + 1] - 0.371 * k - 0.27 * drop,
      vertices[i + 2] * (1 - 0.194 * drop)
    );
  }
  const mantle = pair('Median and lesser coverts', 843, 306, 85, ruffles);

  return (time, flick = 0, fluff = 0, rest = 0, lag = 0) => {
    for (let i = 0; i < 2; i++) {
      const ruffle = fluff * (1 + 0.12 * sin(time * 6 + i));
      tail[i].rotation.z = 1.16 * rest - 0.095 * flick;
      tail[i].morphTargetInfluences[0] = smooth(0, 0.87, rest);
      bridge[i].morphTargetInfluences[0] = smooth(0.04, 0.98, rest);
      const sweep = (i === 0 ? 1 : -1) * (1 - rest);
      tail[i].rotation.y = 0.014 * flick + 0.279 * sweep;
      bridge[i].rotation.y = 0.102 * sweep;
      blades[i].rotation.set(0, 0.041 * ruffle, 0.027 * ruffle);
      coverts[i].rotation.set(-0.013 * ruffle, 0.075 * ruffle, 0.011 * ruffle);
      mantle[i].morphTargetInfluences[0] = rest;
      // The scapulars lift before the short feathers by the tail.
      const mantleWeights = mantle[i].morphTargetInfluences;
      mantleWeights[1] = 0.046 * (1 - cos((time * 4 * PI) / 3)) + fluff;
      mantleWeights[2] = 0.039 * (1 - cos((time * 4 * PI) / 3 - 0.62)) + 0.48 * fluff + 0.59 * lag;
      mantle[i].rotation.set(-0.009 * ruffle, 0.022 * ruffle, -0.012 * ruffle);
    }
  };
}
