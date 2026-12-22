import * as T from 'three/webgpu';
import {
  fog,
  vec3,
  smoothstep,
  positionView,
  positionWorld,
  sin as wave,
  positionLocal,
  mix,
  max,
} from 'three/tsl';

const { sin, cos, PI, abs, sqrt } = Math;
const V = (...p) => new T.Vector3(...p);
const tau = 2 * PI;
const radius = 36.7;
const target = V(0, 6, 0);
const initialPitch = 0.051;
const eye = V(0, Math.sin(initialPitch), Math.cos(initialPitch)).multiplyScalar(radius).add(target);
const horizonScale = 2.5;

function sequence(seed) {
  return () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
}

// Six face frames, with right-handed winding. The lattice contains air
// as well as stone; only faces along their common boundary are emitted.
const frames = [];
for (let k = 0; k < 3; k++) {
  const axes = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  const [n, u, v] = [0, 1, 2].map((i) => axes[(i + k) % 3]);
  frames.push([n, u, v], [n.map((x) => -x), v, u]);
}
const corners = [
  [-1, -1],
  [1, -1],
  [1, 1],
  [-1, 1],
];
function masonry(scene, random) {
  const xyz = [],
    colors = [],
    indices = [];
  let ox = 0,
    oz = 0,
    c = 1,
    s = 0;
  function at(x, z, yaw = 0) {
    ox = x;
    oz = z;
    c = cos(yaw);
    s = sin(yaw);
  }
  function vertex(x, y, z, tone) {
    xyz.push(ox + c * x + s * z, y, oz - s * x + c * z);
    colors.push(tone * 1.04, tone, tone * 0.9);
  }
  function quad() {
    const a = xyz.length / 3 - 4;
    indices.push(a, a + 1, a + 2, a, a + 2, a + 3);
  }
  function box(x, y, z, w, h, d, tone = 0.74) {
    for (const [n, u, v] of frames) {
      for (const [i, j] of corners) {
        vertex(
          x + w * 0.5 * (n[0] + i * u[0] + j * v[0]),
          y + h * 0.5 * (n[1] + i * u[1] + j * v[1]),
          z + d * 0.5 * (n[2] + i * u[2] + j * v[2]),
          tone
        );
      }
      quad();
    }
  }
  function sponge(x, y, z, w, h, d, level, decay = 0) {
    const size = 3 ** level,
      step = size + 2,
      plane = step * step;
    const solid = new Uint8Array(step ** 3);
    const index = (i, j, k) => 1 + i + (1 + j) * step + (1 + k) * plane;
    function carve(i, j, k, r) {
      if (r === 1) {
        // The broken edge is biased towards the top and east face.
        const wear = (j / size) ** 4 + 0.28 * (i / size) ** 3;
        solid[index(i, j, k)] = random() > decay * wear ? 1 : 0;
        return;
      }
      const a = r / 3;
      for (let u = 0; u < 3; u++)
        for (let v = 0; v < 3; v++)
          for (let b = 0; b < 3; b++) {
            if ((u === 1) + (v === 1) + (b === 1) < 2) carve(i + u * a, j + v * a, k + b * a, a);
          }
    }
    carve(0, 0, 0, size);
    const stride = ([i, j, k]) => i + j * step + k * plane;
    const faces = frames.map(([n, u, v]) => [n, u, v, stride(n), stride(u), stride(v)]);
    for (let i = 0; i < size; i++)
      for (let j = 0; j < size; j++)
        for (let k = 0; k < size; k++) {
          const cell = index(i, j, k);
          if (!solid[cell]) continue;
          const base = 0.52 + 0.45 * random() + 0.124 * sin(j * 0.7);
          const inside = Math.min(i, j, k, size - 1 - i, size - 1 - j, size - 1 - k);
          const value = base / (1 + inside * 0.65);
          for (const [n, u, v, dn, du, dv] of faces) {
            const air = cell + dn;
            if (solid[air]) continue;
            for (const [a, b] of corners) {
              const sides = solid[air + a * du] + solid[air + b * dv];
              const shade = 1 - 0.34 * sides - 0.2 * solid[air + a * du + b * dv];
              const pos = (coord, axis) =>
                (coord + 0.5 + (n[axis] + a * u[axis] + b * v[axis]) * 0.5) / size - 0.5;
              vertex(x + pos(i, 0) * w, y + pos(j, 1) * h, z + pos(k, 2) * d, value * shade);
            }
            quad();
          }
        }
  }
  // Fractured columns with an irregular six-sided section. Neighboring
  // shards share a fault direction but break at different heights.
  function basalt(x, z, w, h, depth, lean, tone) {
    const rings = [],
      count = 6,
      phase = random() * tau;
    for (let k = 0; k < count; k++) {
      const angle = phase + (tau * k) / count;
      const a = w * cos(angle) * (0.8 + random() * 0.4),
        b = w * sin(angle);
      rings.push([
        [x + a * 1.65 - lean, h - depth, z + b * 1.65],
        [x + a, h - w * (0.55 + random()), z + b],
        [x + a * 0.72, h + w * (random() - 0.5), z + b * 0.72],
      ]);
    }
    for (let i = 0; i < count; i++) {
      const l = rings[i],
        r = rings[(i + 1) % count];
      for (let j = 0; j < 2; j++) {
        vertex(...l[j], tone * 0.62);
        vertex(...l[j + 1], tone);
        vertex(...r[j + 1], tone);
        vertex(...r[j], tone * 0.62);
        quad();
      }
      vertex(...l[2], tone);
      vertex(x, h + w * 0.1, z, tone);
      vertex(...r[2], tone);
      const a = xyz.length / 3 - 3;
      indices.push(a, a + 1, a + 2);
    }
  }
  function finish(name, cast, parent = scene) {
    const g = new T.BufferGeometry();
    g.setAttribute('position', new T.Float32BufferAttribute(xyz, 3));
    g.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
    g.setIndex(indices);
    g.computeVertexNormals();
    const m = new T.Mesh(g, new T.MeshLambertMaterial({ vertexColors: true }));
    m.castShadow = m.receiveShadow = cast;
    m.name = name;
    parent.add(m);
    xyz.length = colors.length = indices.length = 0;
    return m;
  }
  return { at, box, sponge, basalt, finish };
}

export function tower() {
  const scene = new T.Scene();
  scene.background = new T.Color(0xffffff);
  const random = sequence(24667);
  const { at, box, sponge, basalt, finish } = masonry(scene, random);

  // Fade the roots of the towers into a low sea of mist.
  const y = positionWorld.y.add(
    wave(positionWorld.x.mul(0.74).add(positionWorld.z.mul(0.5))).mul(0.28)
  );
  // Separate the shore from the causeway by radius, independent of bearing.
  const distant = smoothstep(25, 48, positionWorld.xz.length());
  const distance = positionView.z.negate().div(mix(1, horizonScale, distant));
  const air = max(smoothstep(33, 65, distance), distant.mul(0.17));
  // On the far shore only the tops of the ruins stand clear of the mist.
  const ridge = positionLocal.y
    .add(wave(positionLocal.x.mul(0.38).add(positionLocal.z.mul(0.6))).mul(0.75))
    .add(wave(positionLocal.z.mul(0.87)).mul(0.51));
  const mistHeight = mix(y, positionLocal.y, distant);
  const veil = smoothstep(-1.65, 6.8, ridge).mul(0.55).add(0.259);
  const bank = smoothstep(5.6, 11.5, positionWorld.z).mul(distant.oneMinus());
  const clear = smoothstep(mix(-2.45, 0.16, bank), mix(2.1, 2.64, bank), mistHeight).mul(
    air.oneMinus()
  );
  // Keep the mist on the near bank fixed. Only the outer edge of the
  // distant view feathers into the paper as the eye moves around the keep.
  const bankAngle = positionWorld.x.abs().div(max(1, positionWorld.z.negate().add(eye.z)));
  const viewAngle = positionView.x.abs().div(max(1, positionView.z.negate()));
  const cloud = smoothstep(0.29, 0.376, mix(bankAngle, viewAngle, distant));
  const transmission = clear.mul(cloud.oneMinus()).mul(mix(1, veil, distant));
  scene.fogNode = fog(vec3(1), transmission.oneMinus());

  const sun = new T.DirectionalLight(0xfff6ed, 3.74);
  sun.position.set(21, 22, 13);
  sun.target.position.set(-1, 5, 0);
  sun.castShadow = true;
  Object.assign(sun.shadow.camera, {
    left: -14,
    right: 14,
    top: 14,
    bottom: -14,
    near: 1,
    far: 62,
  });
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.00012;
  sun.shadow.normalBias = 0.016;
  sun.shadow.radius = 1.55;
  const sky = new T.HemisphereLight(0xf9f8ff, 0xd8bfb0, 0.41);
  const rim = new T.DirectionalLight(0xe3edff, 0.94);
  rim.position.set(-6, 4, -8);
  scene.add(sun, sun.target, sky, rim);

  function outcrop(x, z, width, top, count) {
    at(x, z);
    for (let j = 0; j < count; j++) {
      const a = random() * tau,
        r = sqrt(random());
      const h = top + width * (0.27 - r ** 3 * 0.86 + random() * 0.32);
      const w = width * (0.06 + 0.135 * random() ** 2);
      basalt(
        r * width * cos(a),
        r * width * sin(a) * 0.78,
        w,
        h,
        h + 6,
        -0.4 + 0.67 * random(),
        0.087 + 0.51 * random()
      );
    }
  }
  function terraces(x, y, z, w, d, n, step) {
    for (let i = 0; i < n; i++)
      box(
        x,
        y + i * step,
        z,
        w - i * step * 1.92,
        step,
        d - i * step * 1.92,
        0.65 + random() * 0.25
      );
  }
  function pinnacle(x, z, base, width, height) {
    box(x, base + height * 0.41, z, width, height * 0.82, width, 0.58);
    sponge(x, base + height * 0.87, z, width * 1.14, height * 0.28, width * 1.14, 1, 0.19);
    for (let k = 0; k < 3; k++)
      box(
        x,
        base + height * (1.01 + k * 0.036),
        z,
        width * (1.1 - 0.24 * k),
        height * 0.036,
        width * (1.1 - 0.24 * k)
      );
  }

  // The nearest keep. The lintel and the feet are cut at the same
  // ratios, on two different scales.
  outcrop(-2.5, 0, 4.4, 0.86, 370);
  at(-2.5, 0, 0.31);
  box(0, -1.15, 0, 5.55, 5.62, 5.55);
  terraces(0, 1.62, 0, 6.18, 6.18, 8, 0.087);
  sponge(0, 4.23, 0, 4.56, 4.05, 4.56, 2, 0.07);
  terraces(0, 6.25, 0, 5.16, 5.16, 5, 0.087);
  sponge(0, 9.21, 0, 5.04, 5.04, 5.04, 3, 0.09);
  for (const side of [-1, 1]) {
    for (let i = -1; i <= 1; i++) {
      const shift = i * 0.19;
      const high = side === -1 ? 13.49 : 11.98;
      const h = high - random() * 0.79 - abs(i) * 0.33;
      const x = side * 2.12 + shift;
      box(x, (h + 2.18) * 0.5, 2.43, 0.17, h - 2.18, 0.55, 0.7 + random() * 0.24);
      box(x, h - 0.16, 2.43, 0.22, 0.07, 0.54);
    }
    for (const edge of [-1, 1]) {
      const x = side * 1.91,
        z = edge * 1.91;
      sponge(x, 12.36, z, 1.24, 1.34, 1.24, 2, 0.33);
      if (side === -1) pinnacle(x, z, 12.92, 0.36, random() * 1.53 + 0.68);
    }
    for (let i = 0; i < 8; i++) {
      const x = side * (2.26 + 0.125 * i);
      const height = 5.3 - 0.36 * i + 0.48 * random();
      box(x, height / 2 - 0.3, 1.68, 0.128, height + 1, 0.78 + random() * 0.24, 0.6);
    }
    for (let j = 0; j < 4; j++) {
      const x = side * (2.48 + 0.145 * j);
      pinnacle(x, -1.63, -0.68, 0.39, 9 - 1.15 * j + 0.6 * random());
    }
  }
  // A single smaller copy of the keep hangs above the open crown.
  const fragment = masonry(scene, random);
  fragment.sponge(0, 0, 0, 1.225, 1.225, 1.225, 2);
  const stone = fragment.finish('Suspended stone', true);
  stone.rotation.y = 0.31;
  stone.position.x = -2.28;
  for (let i = 0; i < 48; i++) {
    const x = (random() - 0.5) * 5.05;
    const z = (random() - 0.5) * 5.05;
    const size = 0.04 + random() ** 3 * 0.26;
    if (abs(x) > 1.2 || abs(z) > 1.2) box(x, 11.72 + size * 0.6, z, size, size * 1.2, size, 0.7);
  }
  // Unfinished, fluted buttresses and traces of the outer galleries.
  for (const side of [-1, 1]) {
    for (let i = 0; i < 5; i++) {
      const x = side * (2.47 + i * 0.21),
        z = 0.27 - 0.12 * i;
      const high = (side < 0 ? 12 : 8) - 0.78 * i - 0.55 * random();
      box(x, high / 2 - 1, z, 0.26, high + 2, 0.97, 0.42);
      box(x, high / 2 - 1, z + 0.51, 0.064, high + 2, 0.094, 0.85);
      for (const dy of [0, 0.13, 0.58]) box(x, high - dy, z, 0.32, 0.07, 1.12);
      if (i % 2 === 0) pinnacle(x, z, high, 0.24, random() * 1.36);
    }
    for (const ix of [1.17, 1.43, 1.76]) {
      const x = side * ix;
      for (let i = 0; i < 9; i++) {
        const z = 2.32 + i * 0.057;
        const h = 3.75 - i * 0.25 + random() * 0.31;
        box(x, 2.29 + h / 2, z, 0.215, h, 0.068, 0.39 + random() * 0.29);
      }
    }
    for (const y of [1.78, 5.91, 6.33, 6.64, 11.68]) {
      for (let i = 0; i < 42; i++) {
        const t = i / 41 - 0.5;
        const depth = 0.06 + random() ** 3 * 0.24;
        const reach = y > 6.5 ? 2.52 : 2.33;
        if (t * side > 0) box(t * reach * 2, y, reach, 0.108, depth, 0.36, 0.73);
        box(side * reach, y, t * reach * 2, 0.32, depth, 0.11, 0.56);
      }
    }
  }
  // The courses echo the outer third of the grid.
  for (const side of [-1, 1]) {
    for (let i = 0; i < 9; i++) {
      const x = side * (2.39 + 0.118 * i);
      const h = 6.28 - i * 0.46 + random() * 0.28;
      box(x, h * 0.5 - 1, 2.43, 0.078, h + 2, 0.23 + random() * 0.43, 0.58);
      if (i % 3 === 0) sponge(x, h + 0.03, 2.45, 0.19, 0.34, 0.43, 1);
    }
    for (let i = 0; i < 10; i++) {
      const y = 2.7 + i * 0.58;
      box(side * 2.17, y, 2.73, 0.69, 0.041, 0.053, 0.39);
    }
  }
  finish('Menger keep', true);

  // The causeway runs from the lower portal into the foreground.
  const start = V(-1.84, 2.3, 2.1),
    end = V(6.1, 2.3, 11.34),
    span = start.distanceTo(end);
  at(start.x, start.z, Math.atan2(end.x - start.x, end.z - start.z));
  const bays = 7,
    unit = span / bays;
  const deck = (i) => 3.57 - (1.28 * i) / bays;
  for (let i = 0; i <= bays; i++) {
    const z = i * unit,
      y = deck(i);
    box(0, (y - 6.6) * 0.5, z, 0.57, y + 5.4, 0.34, 0.36);
    for (const side of [-1, 1]) box(0.303 * side, (y - 6.6) * 0.5, z, 0.06, y + 5.5, 0.14, 0.74);
    for (let j = 0; j < 8; j++)
      box(0, y - 0.94 + j * 0.084, z, 0.65 + j * 0.051, 0.087, 0.4 + 0.023 * j * j, 0.49);
    for (const side of [-1, 1]) {
      box(0.49 * side, y + 0.08, z, 0.122, 0.51, 0.147, 0.34);
      box(0.49 * side, y + 0.36, z, 0.151, 0.055, 0.17, 0.84);
    }
    if (i === bays) continue;
    box(0, y - 0.33, z + unit * 0.5, 0.99, 0.29, unit, 0.37);
    for (let j = 0; j < 12; j++) {
      const step = deck(i + j / 12),
        k = z + ((j + 0.5) * unit) / 12;
      box(0, step - 0.11, k, 1.08, 0.22, unit / 12 - 0.005, 0.5 + random() * 0.4);
      for (const side of [-1, 1]) box(side * 0.513, step, k, 0.116, 0.132, unit / 12, 0.66);
    }
  }
  outcrop(end.x, end.z, 3.71, 0.07, 440);
  at(end.x, end.z, 0.38);
  terraces(0, 0.22, 0, 6.64, 6.21, 22, 0.096);
  pinnacle(1.68, -0.62, 1.4, 0.32, 2.15);
  pinnacle(2.07, -0.94, 0.75, 0.5, 2.07);
  for (let j = 0; j < 150; j++) {
    const a = (j % 3 === 0 ? -1 : 1) * (1.24 + random() * 2.23),
      z = random() * 4.39 - 1.28;
    const w = 0.044 + random() ** 3 * 0.23;
    const y = 2.29 - Math.max(0, Math.max(abs(a) - 1.29, z - 1.13)) * 1.04;
    basalt(a, z, w, y + random() * w * 2.4, 1.82, 0.24, 0.09 + 0.33 * random());
  }
  finish('Causeway', true);
  const station = 0.764;
  const stop = start.clone().lerp(end, station);
  stop.y = deck(station * bays);
  traveller(scene, stop);

  // Batch each shore separately for frustum culling. Scale about the
  // opening eye to push the ruins beyond the orbit without resizing them
  // in that view. Each sector's positive z points back toward the keep.
  const horizon = new T.Group();
  horizon.name = 'Distant ruins';
  horizon.scale.setScalar(horizonScale);
  horizon.position.y = eye.y * (1 - horizonScale);
  scene.add(horizon);
  const offset = eye.z * (1 - 1 / horizonScale);
  function coast(name, sector) {
    const m = finish(name, false, horizon);
    const angle = (sector * tau) / 8;
    m.rotation.y = angle;
    m.position.set(-sin(angle) * offset, 0, -cos(angle) * offset);
  }

  function ruin(x, z, w, top, detail = false) {
    outcrop(x, z, 1.53 * w, top * 0.18, detail ? 85 : 34);
    at(x, z, random() * 1.48);
    box(0, top * 0.3 - 2, 0, w, top * 0.6 + 4, w, 0.54);
    sponge(0, top * 0.8, 0, w, top * 0.43, w, 2, 0.35);
    for (let j = 0; j < (detail ? 8 : 4); j++) {
      const side = j % 2 ? -1 : 1;
      pinnacle(
        side * w * (0.32 + random() * 0.34),
        w * (random() - 0.5),
        -1,
        w * 0.19,
        top * (0.34 + 0.76 * random())
      );
    }
  }

  // Spans disappear into the mist at both ends. Some are broken midway.
  function aqueduct(x, z, angle, height, length, gap) {
    at(x, z, angle);
    for (let i = 0; i < length; i++) {
      const bay = i - Math.floor(length * 0.44);
      const d = bay * 0.82,
        h = height - 0.084 * bay;
      if (i >= gap && i < gap + 3) continue;
      box(0, h * 0.5 - 1, d, 0.31, h + 2, 0.15, 0.34);
      box(0, h, d + 0.41, 0.38, 0.23, 0.85, 0.27);
      for (let j = 0; j < 3; j++) box(0, h - 0.31 + j * 0.068, d, 0.31, 0.08, 0.19 + 0.127 * j);
    }
  }

  // Pairs of upright stones, split by a narrow shaft of daylight.
  function gate(x, z, w, h) {
    outcrop(x, z, w * 1.45, 1.27, 44);
    at(x, z, random() * 0.72 - 0.36);
    for (const side of [-1, 1]) {
      const height = h * (0.91 + random() * 0.09);
      const pier = side * w * 0.39;
      box(pier, height / 2 - 1, 0, w * 0.27, height + 2, w * 0.45, 0.37);
      for (let i = 0; i < 4; i++) {
        box(
          pier + side * (0.17 + 0.079 * i) * w,
          height / 2 - 1 - 0.45 * i,
          0,
          w * 0.082,
          height + 0.29 - 0.9 * i,
          w * 0.33,
          0.48
        );
        box(
          pier - side * (0.154 + 0.04 * i) * w,
          height - i * 0.16 - 0.19,
          0,
          w * 0.061,
          0.84,
          w * 0.38,
          0.41
        );
      }
    }
  }

  function needles(x, z, w, h) {
    outcrop(x, z, 1.34 * w, 1.15, 43);
    at(x, z, random() * 0.7);
    for (let k = -3; k <= 3; k++) {
      const high = h * (1 - 0.17 * abs(k)) * (0.83 + 0.17 * random());
      const depth = random() - 0.5;
      const thick = w * (0.062 + 0.073 * random());
      box(k * w * 0.16, high / 2 - 1, depth, thick, high + 2, thick * 1.64, 0.36);
      box(k * w * 0.16, high - 0.38, depth, thick * 1.23, 0.084, thick * 1.83, 0.41);
    }
  }

  // From the causeway, the nearest outliers flank a quieter opening.
  ruin(4.85, -12.7, 1.64, 6.25, true);
  ruin(13.25, -15.5, 1.49, 4.95, true);
  ruin(-11.3, -10.55, 1.99, 8.81, true);
  ruin(-13.7, -17.2, 2.1, 5.4);
  outcrop(-1.9, -19, 4.35, 0.64, 62);
  outcrop(11.5, -19.9, 3.1, 1.18, 56);
  aqueduct(-10.92, -10.4, -1.96, 4.56, 28, 20);
  coast('Western aqueduct', 0);

  needles(-10, -10.9, 3.3, 7.4);
  gate(-1.1, -14.4, 4, 9);
  outcrop(5.8, -16.1, 4.8, 1.48, 52);
  ruin(9.8, -11.2, 1.73, 5.7);
  coast('Split gate', 1);

  ruin(-12, -13.8, 2.6, 7.2);
  outcrop(-5.2, -15, 3.6, 2.18, 65);
  needles(2.7, -11.4, 2.17, 9.7);
  needles(6.2, -14.5, 1.57, 8.3);
  aqueduct(8.2, -13.4, -1.24, 4.6, 21, 14);
  ruin(-4.35, -11.5, 1.6, 7.9);
  coast('Needles', 2);

  gate(-9.6, -15.5, 2.8, 7.7);
  ruin(-3.6, -11.3, 1.95, 7.68);
  ruin(5.9, -13, 2.67, 8.1);
  outcrop(12.5, -14.6, 4.5, 1.65, 43);
  needles(11.6, -12.8, 1.9, 7.2);
  coast('Twin keeps', 3);

  ruin(-10.5, -11.3, 2.08, 8.1);
  aqueduct(-3.2, -13.9, -1.72, 5.8, 27, 11);
  needles(-0.65, -16.4, 1.54, 6.1);
  gate(8.3, -10.7, 3.86, 7.7);
  needles(13, -17.5, 2, 5.2);
  coast('Broken spans', 4);

  needles(-10.8, -14.2, 1.9, 8.9);
  outcrop(-4, -11, 4.8, 1.7, 52);
  ruin(2.4, -14.2, 2.21, 6.9);
  ruin(11.8, -13, 2.01, 9.2);
  gate(-4.3, -12.4, 2.65, 6.25);
  coast('Old citadel', 5);

  gate(-6.8, -11.7, 3.21, 7.5);
  needles(-0.8, -16, 2.93, 6.4);
  aqueduct(-3.8, -12.9, 1.35, 4.75, 30, 18);
  outcrop(5.25, -16, 4.4, 1.76, 42);
  ruin(11, -11.65, 1.93, 8.26);
  needles(5.45, -13, 1.78, 7.6);
  // A row of bare piers where the aqueduct meets the cliff.
  at(-12.6, -12.1, 0.45);
  for (const [x, top] of [
    [-1.6, 6.1],
    [-0.3, 8.7],
    [0.98, 8.3],
    [2.26, 5.5],
  ]) {
    box(x, top / 2 - 1, 0, 0.73, top + 2, 0.84, 0.44);
    box(x, top - 0.26, 0, 1.04, 0.37, 1, 0.38);
  }
  coast('Eastern aqueduct', 6);

  ruin(-10.7, -14.7, 1.59, 8);
  ruin(-6.5, -10, 1.07, 5.1);
  gate(-0.2, -15.5, 3.6, 9.1);
  needles(9, -13, 2.6, 7.6);
  needles(-9.45, -13, 1.8, 8.35);
  coast('Far gate', 7);

  const camera = new T.PerspectiveCamera(34, 4 / 3, 0.2, 312);

  function update(t) {
    const a = 0.137 * sin((t * tau) / 90),
      pitch = initialPitch + 0.033 * sin((t * tau) / 90);
    camera.position
      .set(sin(a) * cos(pitch), sin(pitch), cos(a) * cos(pitch))
      .multiplyScalar(radius)
      .add(target);
    camera.lookAt(target);
    stone.position.y = 14.34 + 0.092 * sin((t * tau) / 30);
  }
  return { scene, camera, update, focusDistance: radius };
}

// A lone walker gives the cut stone a scale.
function traveller(scene, stop) {
  const figure = new T.Group();
  figure.name = 'Traveller';
  figure.position.copy(stop);
  figure.rotation.y = 0.79;
  figure.scale.setScalar(1.09);
  const cloth = new T.MeshLambertMaterial({ color: 0x342322, side: T.DoubleSide });
  const leather = new T.MeshLambertMaterial({ color: 0x160f0e });
  function part(geometry, material, x, y, z) {
    const m = new T.Mesh(geometry, material);
    m.position.set(x, y, z);
    m.castShadow = true;
    figure.add(m);
    return m;
  }
  for (const side of [-1, 1]) {
    part(
      new T.CylinderGeometry(0.037, 0.026, 0.27, 9),
      leather,
      0.046 * side,
      0.135,
      side * 0.05
    ).rotation.x = -0.21 * side;
    part(
      new T.SphereGeometry(0.04, 9, 6),
      leather,
      0.046 * side,
      0.027,
      0.058 * side - 0.018
    ).scale.set(0.75, 0.63, 1.53);
  }
  const coat = new T.CylinderGeometry(1, 1, 1, 40, 16, true);
  const points = coat.attributes.position;
  for (let i = 0; i < points.count; i++) {
    const x = points.getX(i),
      z = points.getZ(i);
    const t = 0.5 - points.getY(i);
    const a = Math.atan2(x, z);
    const width = 0.093 + 0.073 * t ** 3 + 0.029 * sin(t * PI * 2) + 0.012 * sin(9 * a + t);
    const flare = t * t * (0.6 + z * 0.4);
    points.setXYZ(
      i,
      x * width + 0.199 * flare,
      0.64 - t * 0.528 + 0.152 * flare + 0.019 * sin(a * 5) * t,
      z * width * 0.74 + 0.247 * flare - 0.04
    );
  }
  coat.computeVertexNormals();
  part(coat, cloth, 0, 0, 0);
  part(new T.SphereGeometry(0.085, 18, 12), cloth, 0, 0.694, -0.055).scale.set(0.9, 1.2, 1.12);
  part(new T.CylinderGeometry(0.01, 0.012, 0.91, 8), leather, -0.156, 0.46, -0.149).rotation.x =
    0.12;
  part(new T.SphereGeometry(0.044, 11, 8), leather, -0.132, 0.498, -0.104).scale.set(1, 1, 2.09);
  scene.add(figure);
}
