import * as T from 'three/webgpu';
import { epidermis } from './epidermis.js';

// Dimensions follow the study plate. The positive depth axis faces the observer.
export function perch(scene) {
  let seed = 124139;
  const rand = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296,
    jitter = () => rand() * 2 - 1,
    { sin, cos, PI, sqrt, abs, exp, pow } = Math,
    turn = 2 * PI,
    v = (x, y, z = 0) => new T.Vector3(x, y, z),
    plus = (p, d, s = 1) => p.clone().addScaledVector(d, s),
    clamp = (x) => Math.max(0, Math.min(1, x)),
    mix = (a, b, u) => a + (b - a) * u,
    palette = new Map(),
    color = (a) =>
      typeof a === 'object' ? a : (palette.get(a) ?? palette.set(a, new T.Color(a)).get(a)),
    blend = (a, b, u) => color(a).clone().lerp(color(b), clamp(u)),
    shade = (a, l) => color(a).clone().multiplyScalar(l);
  const map = epidermis();
  let uv = [],
    pos = [],
    index = [],
    colors = [];
  function grid(n, m, fn) {
    let k = pos.length / 3;
    for (let j = 0; j <= m; j++)
      for (let i = 0; i <= n; i++, k++) {
        let [p, c, u = 0.224, v = 0.25] = fn(i / n, j / m, i, j);
        uv.push(u, v);
        pos.push((p.x - 720) / 230, (543 - p.y) / 230, p.z / 230);
        color(c).toArray(colors, colors.length);
        if (i && j) index.push(k - n - 2, k - n - 1, k, k - n - 2, k, k - 1);
      }
  }
  function bake(name, params = {}) {
    const geometry = new T.BufferGeometry();
    geometry.setIndex(index);
    geometry.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
    geometry.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
    if (params.map) geometry.setAttribute('uv', new T.Float32BufferAttribute(uv, 2));
    uv = [];
    geometry.computeVertexNormals();
    const mesh = new T.Mesh(
      geometry,
      new T.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.86,
        side: T.DoubleSide,
        ...params,
      })
    );
    mesh.castShadow = mesh.receiveShadow = true;
    mesh.name = name;
    scene.add(mesh);
    pos = [];
    index = [];
    colors = [];
    return mesh;
  }
  function axes(d) {
    const u = v()
      .crossVectors(d, abs(d.z) < 0.97 ? v(0, 0, 1) : v(0, 1))
      .normalize();
    return [u, v().crossVectors(d, u).normalize()];
  }
  const radial = ([u, w], a) => plus(u.clone().multiplyScalar(cos(a)), w, sin(a));
  function rod(path, r, ink, n = 7, m = 10) {
    let line = new T.CatmullRomCurve3(path),
      p,
      axis,
      d,
      thick;
    grid(n, m, (s, t, i) => {
      if (!i) {
        p = line.getPoint(t);
        d = line.getTangent(t);
        axis = axis ? [v().crossVectors(axis[1], d).normalize(), axis[1]] : axes(d);
        axis[1] = v().crossVectors(d, axis[0]).normalize();
        thick = r(t);
      }
      return [plus(p, radial(axis, turn * s), thick), ink(t, s)];
    });
  }
  function seedpod(p, d, r, h, c, n = 7, m = 5) {
    const axis = axes(d);
    grid(n, m, (s, t) => [
      plus(plus(p, d, h * cos(t * PI)), radial(axis, turn * s), r * sin(PI * t)),
      c,
    ]);
  }
  function thorn(p, d, l, w, base = 0x7b401f, tip = 0xf2dcac) {
    const axis = axes(d),
      bend = radial(axis, turn * rand()).multiplyScalar(jitter() * 0.04 * l);
    grid(w > 1.4 ? 6 : 4, 3, (s, t) => [
      plus(
        plus(plus(p, d, l * t), bend, t * (1 - t) * 4),
        radial(axis, s * turn),
        w * pow(1 - t, 0.89)
      ),
      blend(base, tip, pow(t, 0.52)),
    ]);
  }
  // The flower bases and tunas retain small felted areoles.
  function fruitAreole(p, d, r, ripe) {
    const axis = axes(d);
    seedpod(p, d, r, r * 0.49, 0x95613b, 11, 6);
    for (let i = 0; i < (ripe ? 13 : 9); i++) {
      const f = radial(axis, turn * rand()),
        dist = r * sqrt(rand());
      const q = plus(plus(p, f, dist * 0.87), d, 0.31 * r);
      const length = r * (0.53 + 1.18 * rand());
      const along = plus(d, f, rand() * 1.21).normalize();
      thorn(q, along, length, 0.66, 0x85552f, 0xe7ca90);
    }
    const tilt = 0.84 * jitter();
    const ivory = rand() < 0.22 ? 0xe7c593 : 0xfff5de;
    if (!ripe) {
      const angle = tilt + 0.2 * jitter();
      const reach = (abs(d.z) < 0.42 ? 0.44 : 0.79) + rand() * 0.49;
      const along = plus(d.clone().multiplyScalar(cos(reach)), radial(axis, angle), sin(reach));
      const l = 22 * 0.89 * (0.79 + rand() * 0.47);
      const width = r * 0.246 * (0.7 + rand() * 0.56);
      thorn(p, along, l, width, 0x864422, ivory);
    }
  }

  // O. engelmannii. A flattened central spine and two diverging arms,
  // sometimes an erect spine, with shorter radials high on the cushion.
  // Bearings lie in the local tangent plane. Inclination is measured
  // from the outward normal, so profiles differ around the pad margin.
  const pads = [],
    areoles = [];
  function padAreole(p, d, length, rim, blocked) {
    const down = rim ? v(0, 0, 1) : v(0, 1, 0);
    down.addScaledVector(d, -down.dot(d)).normalize();
    const frame = [down, v().crossVectors(d, down).normalize()];
    const age = rand(),
      phase = turn * rand();
    const r = (length < 35 ? 5.6 : length < 70 ? 7.9 : 11.9) * (1 + 0.135 * jitter());
    const wool = blend(0xb07538, 0x775039, age);
    const fan = rim ? 0.43 * jitter() : 0.62 * jitter() - 0.06;
    const radius = (a) =>
      r *
      (0.96 +
        0.09 * cos(2 * a + phase) +
        0.068 * sin(5 * a - phase) +
        0.045 * cos(9 * a + 0.7 * phase));
    const root = (a, u, h) => plus(plus(p, radial(frame, a), u * radius(a)), d, h * r);

    // Irregular annulus of cork and straw-coloured felt, hollow at the centre.
    grid(24, 7, (s, t) => {
      const a = s * turn;
      const u = 1.31 * (1 - t);
      const ridge = exp(-((u - 0.74) ** 2) / 0.12);
      const h = 0.26 + 0.26 * ridge - (0.61 * u ** 4) / 3 + 0.062 * cos(7 * a + 3 * t + phase);
      const c = blend(0x4c2f24, wool, ridge);
      return [
        root(a, u, h),
        shade(blend(c, 0xeed8ac, 0.19 * ridge * ridge), 0.67 + 0.35 * jitter() + 0.17 * cos(6 * a)),
      ];
    });
    // Short twisted fibres in small tufts and taller, unequal glochids.
    const tufts = length < 35 ? 8 : 16;
    for (let i = 0; i < tufts; i++) {
      const a = phase + ((i + 0.23 * jitter()) * turn) / tufts;
      const u = 0.75 + 0.25 * jitter(),
        height = 0.48 + rand() * 0.64;
      const dir = radial(frame, a);
      for (let j = 0; j < 7; j++) {
        const b = a + 0.26 * jitter(),
          q = root(b, u + 0.18 * jitter(), 0.19);
        const lean = 0.54 + rand() * 1.18;
        const spread = radial(frame, b + PI / 2 + 0.6 * jitter());
        const along = plus(d, dir, lean).normalize();
        const l = r * height * (1.02 + rand() * 0.62),
          sweep = jitter() * l * 0.44;
        const tip = blend(0xb97731, 0xffebbb, rand());
        const w = 0.55 + rand() * 0.92;
        grid(1, 3, (s, t) => [
          plus(plus(q, along, l * t), spread, (2 * s - 1) * w * (1 - t * 0.96) + sweep * t * t),
          blend(0x432515, tip, t ** 0.82),
        ]);
      }
    }
    const bristles = (rim ? 36 : 27) + Math.floor(11 * jitter());
    for (let i = 0; i < bristles; i++) {
      const a = rand() * turn;
      const offset = 0.97 * sqrt(rand());
      const q = root(a, offset, 0.2);
      const dir = plus(d, radial(frame, a + 0.41 * jitter()), 0.17 + rand() * 1.82).normalize();
      const tall = rand() ** 2;
      thorn(
        q,
        dir,
        r * (1.08 + 2.86 * tall),
        0.42 + 0.56 * rand(),
        0x894318,
        blend(0xdb9343, 0xffedbd, rand())
      );
    }
    // Fine felt across the crown, in the gaps between the spine bases.
    for (let i = 0; i < 62; i++) {
      const a = phase + 2.4 * i;
      const u = sqrt((i + 0.5) / 62);
      const q = root(a, u * 0.86, 0.18 + 0.18 * u);
      const across = radial(frame, a + 1.52);
      const dir = plus(d, radial(frame, a + 0.81 * sin(3 * i)), 0.87 * cos(7 * i)).normalize();
      const l = r * (0.66 + 0.28 * sin(13 * i));
      const tip = blend(0x8e4819, 0xf5cf95, 0.5 + 0.45 * cos(27 * i + phase));
      grid(1, 2, (s, t) => [
        plus(plus(q, dir, t * l), across, (s - 0.5) * 1.7 * (1 - t) + t * t * 2.2 * cos(a)),
        blend(0x341b0f, tip, t * t),
      ]);
    }
    function blade(bearing, inclination, span, width) {
      const direction = radial(frame, bearing);
      const axis = plus(d.clone().multiplyScalar(cos(inclination)), direction, sin(inclination));
      const q = root(bearing, 0.41 * sin(inclination), 0.295);
      const [wide, thin] = axes(axis);
      const twist = 0.9 * jitter(),
        angle = turn * rand();
      const bow = radial([wide, thin], turn * rand()).multiplyScalar(span * 0.021 * jitter());
      const ivory = blend(0xfffae5, 0xe2a05e, 0.87 * rand() ** 2);
      const tip = blend(ivory, 0x603119, 0.45 + 0.54 * rand() ** 2);
      // Pads overlap at the joints. Stop growth before another pad's surface
      // so a tip cannot emerge through the face of its neighbour.
      for (let dist = 4; dist < span + 3; dist += 3) {
        const t = dist / span;
        if (blocked(plus(plus(q, axis, dist), bow, 4 * t * (1 - t)), 3)) {
          span = Math.max(0, dist - 6);
          bow.multiplyScalar(0);
          break;
        }
      }
      if (span < 12) return;
      grid(8, 8, (s, t) => {
        const a = turn * s + angle + twist * t;
        const at = plus(plus(q, axis, span * t), bow, 4 * t * (1 - t));
        const w = width * (1 - t) ** 0.78 * (1.0 - 0.19 * exp(-(((t - 0.14) / 0.13) ** 2)));
        at.addScaledVector(wide, w * cos(a));
        at.addScaledVector(thin, w * 0.68 * sin(a));
        // A warm foot, matte ivory faces and a narrow glint on the edges.
        // Rim spines show the darker, weathered side against the sky.
        const bone = blend(0x412310, ivory, (rim ? 0.38 : 1) * (1 - exp(-4.4 * t)));
        const c = blend(bone, tip, (t - 0.66) * 3);
        return [
          at,
          shade(
            c,
            1.04 +
              0.64 * cos(3 * turn * s + angle) +
              0.34 * cos(turn * s) +
              0.08 * sin(23 * t + angle)
          ),
        ];
      });
    }
    const n = length < 35 ? 1 : 2 + (rand() > 0.15);
    const scale = length * (rim ? 1.07 : 1.015);
    const w = Math.min(4.12, r * 0.41) * (rim ? 1.19 : 1);
    for (let i = 0; i < n; i++) {
      const a = fan + [0, -1.12, 1.14][i] + 0.23 * jitter();
      const inclination = (rim ? 0.64 : 1.16) + 0.29 * jitter();
      blade(
        a,
        inclination,
        scale * (i ? 0.53 + 0.41 * rand() : 0.88 + 0.19 * rand()),
        w * (1 + jitter() * 0.19)
      );
    }
    if (length > 46 && rand() < 0.76)
      blade(fan + 2.3 + 0.73 * jitter(), 0.38 + 0.36 * rand(), scale * 0.83, w * 0.8);
    if (length > 34) {
      const count = length > 75 ? 3 : 1 + Math.floor(2 * rand());
      for (let i = 0; i < count; i++) {
        blade(
          fan + 1.88 + i * 1.19 + 0.31 * jitter(),
          1.13 + 0.32 * jitter(),
          Math.min(72, length * 0.77) * (0.64 + 0.51 * rand()),
          w * 0.48
        );
      }
    }
  }

  function pad(cx, cy, edge, base, h, eyes, primary = false) {
    const line = new T.CatmullRomCurve3(
      edge.map(([x, y]) => v(x, y)),
      true
    );
    const R = [];
    for (let p of line.getPoints(1800)) {
      const a = Math.atan2(p.y - cy, p.x - cx);
      R[Math.round((a * 1024) / turn + 1024) % 1024] = Math.hypot(p.x - cx, p.y - cy);
    }
    for (let i = 0; i < 1024; i++) if (!R[i]) R[i] = R[(i + 1023) % 1024] ?? R[(i + 1) % 1024];
    function radius(a) {
      const u = ((a * 1024) / turn + 1024) % 1024,
        i = Math.floor(u);
      return mix(R[i], R[(i + 1) % 1024], u - i);
    }
    const speckle = (x, y) => {
      const a = x * 0.11 + sin(y * 0.041) + cos(x * 0.021);
      const b = y * 0.07 + cos(x * 0.065) + sin(y * 0.025);
      return (
        sin(a + b + sin(b * 3)) * cos(1.33 * b - a * 0.61) +
        0.47 * sin(2.9 * b - 0.6 * a) * sin(a * 2.2 + 0.76 * b)
      );
    };
    function skin(x, y, f) {
      const a = Math.atan2(y - cy, x - cx);
      const rho = Math.hypot(x - cx, y - cy) / radius(a);
      const rise = sqrt(clamp(1 - pow(rho, 4.6))),
        grain = speckle(x, y);
      const rib = sin(x * 0.061 + y * 0.038 + cos(y * 0.042) + 0.5 * sin(x * 0.08));
      let depth =
          rise * (h + 0.58 * grain + 0.87 * rib + 1.66 * sin(x * 0.023 - y * 0.032 + 0.7 * rib)),
        stain = 0;
      for (const [u, w] of eyes) {
        const dx = u - x,
          dy = w - y,
          k = dx * dx + dy * dy;
        if (k > 3600) continue;
        const fold = cos(4 * Math.atan2(dy, dx) + 0.04 * u + 0.014 * dx);
        const halo = exp(-k / (1210 + 210 * fold));
        depth += rise * ((13.3 + 1.9 * fold) * halo - 8.1 * exp(-k / 152));
        stain += exp(-k / (425 + 84 * fold + 36 * grain));
      }
      return [v(x, y, base(x, y) + f * depth), grain, rib, stain, rise];
    }
    grid(primary ? 290 : 132, primary ? 150 : 75, (u, t) => {
      const a = u * turn,
        b = (t - 0.5) * PI,
        r = radius(a) * cos(b);
      const x = cx + r * cos(a),
        y = cy + r * sin(a),
        [p, g, k, s, rise] = skin(x, y, t < 0.5 ? -1 : 1);
      // The pale wax bloom is strongest on the broad, flat faces.
      const cloud =
        0.15 * sin(x * 0.022 - y * 0.017) + 0.13 * cos(y * 0.033 + 0.45 * sin(x * 0.023));
      let tint = blend(0x657e62, 0xa9aea0, 0.4 + 1.14 * cloud + 0.098 * g + 0.04 * k);
      tint = blend(tint, 0xcab66f, 0.1 + 0.49 * (1 - rise) + 0.37 * cloud + 0.065 * k);
      const bloom = sin(0.053 * x + 0.021 * y + 0.74 * k) + cos(0.068 * y + 0.023 * x + 0.42 * g);
      tint = blend(tint, 0xd1cfaf, clamp(bloom - 1.07) * 0.31 * rise);
      tint = blend(tint, 0xb58d49, s * 0.46);
      tint = blend(tint, 0x342313, 1.8 * s - 0.63);
      return [
        p,
        shade(
          tint,
          (0.29 + 1.08 * rise + 0.058 * jitter() * clamp(2.95 * cos(b)) + 0.023 * g) *
            (1 - 0.34 * s)
        ),
        (x - 172) / 1065,
        (y - 594) * 0.000745 + 0.015,
      ];
    });
    function contains(p, padding) {
      const x = p.x,
        y = p.y,
        a = Math.atan2(y - cy, x - cx);
      const r = radius(a);
      if (Math.hypot(x - cx, y - cy) > r + padding) return false;
      const z = base(x, y);
      return abs(p.z - z) < padding + skin(x, y, 1)[0].z - z;
    }
    pads.push(contains);
    for (const [x, y, len = 85] of eyes) {
      let a = Math.atan2(y - cy, x - cx),
        rho = Math.hypot(x - cx, y - cy) / radius(a);
      const rim = rho > 0.954;
      for (let f of rim ? [1] : [1, -1]) {
        let p = rim ? v(cx + radius(a) * cos(a), cy + radius(a) * sin(a), 0) : skin(x, y, f)[0];
        if (rim) p.z = base(p.x, p.y);
        let d;
        if (rim) {
          let delta = v(
            radius(a + 0.01) * cos(a + 0.01) - radius(a - 0.01) * cos(a - 0.01),
            radius(a + 0.01) * sin(a + 0.01) - radius(a - 0.01) * sin(a - 0.01)
          );
          d = v(delta.y, -delta.x).normalize();
          d.z = -0.057;
          d.normalize();
        } else {
          const dx = skin(x + 2, y, f)[0].sub(skin(x - 2, y, f)[0]);
          const dy = skin(x, y + 2, f)[0].sub(skin(x, y - 2, f)[0]);
          d = dx.cross(dy).normalize().multiplyScalar(f);
        }
        // Keep the habit of each areole stable when a neighbour changes.
        const variant = (Math.imul(x, 2654435761) ^ Math.imul(y, 2246822519) ^ f) >>> 0;
        areoles.push({ p, d, len, rim, contains, variant });
      }
    }
    // Healed splits and remnants of cork on older pads.
    function cork(x, y, l, w, angle, f = 1) {
      let shift = rand() * turn;
      grid(14, Math.ceil(l * 0.85), (s, t) => {
        const z = 2 * s - 1;
        const r =
          w *
          pow(sin(PI * t), 0.53) *
          (0.66 + 0.26 * sin(16 * t + shift) + 0.14 * cos(40 * t) + 0.09 * jitter());
        let u = l * (t - 0.5),
          a = z * r + sin(9 * t) * w * 0.18;
        let [p] = skin(x + u * cos(angle) - a * sin(angle), y + u * sin(angle) + a * cos(angle), f);
        const crease = abs(z + 0.23 * cos(12 * t) + jitter() * 0.12);
        const wood = blend(0x715040, 0xd6b998, clamp(crease * 3.5) * (1 - z * z * 0.92));
        p.z += f * (0.4 + 1.55 * sin(PI * clamp(crease)) + 0.71 * jitter());
        return [p, shade(wood, 0.95 + 0.26 * jitter() + 0.16 * sin(8 * a + 3 * t))];
      });
    }
    if (primary) {
      cork(744, 911, 84, 16, -1.08);
      cork(751, 909, 58, 5, -0.74);
      cork(736, 946, 52, 2, -0.64);
      cork(755, 887, 24, 3, -1.38);
      cork(1130, 864, 38, 3, -1.08);
      cork(885, 983, 37, 2, -0.91);
      cork(1054, 936, 22, 2, 0.84);
      cork(1119, 883, 54, 7, -0.43);
      cork(853, 1000, 66, 6, -0.4);
      cork(994, 726, 23, 4, -1.18);
      cork(837, 812, 63, 10, 0.23, -1);
    } else if (cx > 400) cork(cx + 50, cy - 133, 45, 15, 1.27);
    else cork(cx - 69, cy - 105, 29, 5, -0.94);
    return (x, y, f = 1) => skin(x, y, f)[0];
  }
  const surface = pad(
    803,
    908,
    [
      [476, 985],
      [516, 849],
      [582, 783],
      [693, 743],
      [770, 692],
      [869, 639],
      [945, 631],
      [1005, 627],
      [1066, 651],
      [1130, 703],
      [1163, 788],
      [1180, 861],
      [1154, 935],
      [1079, 987],
      [990, 1057],
      [839, 1162],
      [690, 1197],
      [555, 1143],
    ],
    (x, y) => 33 - (x - 575) * 0.196 + (y - 700) * 0.042,
    45,
    [
      [884, 708, 129],
      [739, 779, 147],
      [1012, 806, 157],
      [880, 886, 151],
      [748, 964, 121],
      [1081, 975, 99],
      [633, 900, 74],
      [997, 1054],
      [669, 753, 41],
      [763, 694, 54],
      [1005, 627, 99],
      [1066, 650, 61],
      [1163, 791],
      [1180, 865, 109],
      [568, 882, 41],
      [894, 1114],
      [596, 1031],
      [1031, 699, 62],
      [1134, 869, 79],
      [742, 1103],
    ],
    true
  );
  const secondary = pad(
    508,
    1008,
    [
      [385, 926],
      [418, 874],
      [461, 849],
      [535, 829],
      [589, 844],
      [624, 880],
      [648, 976],
      [603, 1106],
      [526, 1186],
      [442, 1152],
      [386, 1054],
    ],
    (x, y) => 101 - (x - 500) * 0.27 + (y - 930) * 0.036,
    37,
    [
      [461, 849],
      [519, 831, 49],
      [632, 894, 73],
      [644, 970],
      [504, 1004, 70],
      [454, 1085],
      [559, 1133],
    ]
  );
  pad(
    392,
    1073,
    [
      [221, 1056],
      [259, 974],
      [308, 929],
      [369, 913],
      [428, 928],
      [469, 946],
      [523, 1011],
      [547, 1097],
      [511, 1165],
      [416, 1202],
      [311, 1180],
      [251, 1133],
    ],
    (x, y) => 159 + (x - 358) * 0.06 - (y - 982) * 0.12,
    38,
    [
      [257, 978, 100],
      [307, 928, 50],
      [367, 912, 57],
      [467, 945],
      [515, 1006, 41],
      [396, 990, 23],
      [248, 1041, 27],
      [491, 1044, 22],
      [358, 1156, 48],
    ]
  );
  bake('Opuntia · pads', { map, roughness: 0.87 });
  for (const { p, d, len, rim, contains, variant } of areoles) {
    const blocked = (q, margin) => pads.some((test) => test !== contains && test(q, margin));
    if (blocked(p, 6)) continue;
    seed = variant;
    padAreole(p, d, len, rim, blocked);
  }
  bake('Opuntia · areoles, spines and glochids', { roughness: 0.73 });

  // Revisions to the pads should not reseed the feet and flowers.
  seed = 461448682;
  function foot(hip, hock, heel, targets, size) {
    const horn = 0x151210,
      derma = 0x705043,
      scale = 0x957568;
    rod(
      [hip, hip.clone().lerp(hock, 0.65), hock],
      (t) => mix(14, 8, t) * size,
      (t) => blend(0x38261c, derma, t),
      13,
      13
    );
    // Broad overlapping scutes on the front of the tarsus break
    // into smaller irregular plates on its sides and beneath the toes.
    function scaled(path, rad, count) {
      const phase = (t, a) => {
        const arc = cos(turn * a);
        const side = sin(turn * a);
        return (
          t * count +
          0.22 * arc +
          0.079 * sin(t * 38 + side * 3) +
          0.054 * sin(turn * a * 4 + 11 * t) +
          0.34 * sin(turn * a * 6) * clamp(0.6 - arc)
        );
      };
      rod(
        path,
        (t) => rad(t) * (0.972 + 0.04 * cos(t * turn * count)),
        (t, a) => {
          const u = phase(t, a) % 1;
          const ridge = pow(abs(sin(u * PI)), 0.52);
          const shade =
            0.7 + 0.19 * cos(turn * a) + 0.12 * cos(9 * turn * a + 13 * t) + 0.16 * jitter();
          return blend(0x251b18, scale, shade * ridge);
        },
        17,
        count * 6
      );
      // Thin pale raised lips trace the free edge of each scute.
      const line = new T.CatmullRomCurve3(path);
      for (let j = 1; j < count; j++) {
        const t = j / count,
          pt = line.getPoint(t),
          d = line.getTangent(t),
          basis = axes(d);
        const step = line.getLength() / count;
        grid(14, 3, (s, v) => {
          const angle = 0.59 * (s - 0.5);
          const shift = (j - phase(t, angle) + 0.018 + 0.29 * v) * step;
          const p = plus(
            plus(pt, d, shift),
            radial(basis, turn * angle),
            rad(t) * (0.995 + 0.055 * sin(PI * v))
          );
          return [p, blend(0x594a3e, 0xe6d4bb, (0.4 + 0.47 * v) * sin(PI * s) ** 0.31)];
        });
      }
    }
    const delta = heel.clone().sub(hock),
      shaft = delta.length();
    const ankle = plus(hock, delta, 0.26);
    ankle.z += 3;
    scaled(
      [hock, ankle, plus(hock, delta, 0.77), heel],
      (t) => size * (7.19 + 3.17 * pow(abs(2 * t - 1), 3.6) + 2 * exp(-((t - 0.88) ** 2) * 91)),
      Math.floor(shaft / 7)
    );
    seedpod(hock, delta.clone().normalize(), 9.6 * size, 11.5 * size, scale, 12, 9);
    seedpod(heel, v(0, 1), 13 * size, 11 * size, derma, 16, 10);
    for (const [i, [x, y, f, dx, dy]] of targets.entries()) {
      const tip = (size === 1 && i === 1 ? secondary : surface)(x, y, f);
      const clawRoot = plus(surface(x - dx, y - dy, f), v(0, -3, f * 9));
      if (size === 1 && i === 1) clawRoot.z = 91;
      const arc = plus(heel.clone().lerp(clawRoot, 0.32), v(0, -1.61, 6 * f));
      const mid = plus(heel.clone().lerp(clawRoot, 0.64), v(0, 0.94, 6 * f));
      const shaftRadius = size * (i === 1 ? 6.65 : 6.03);
      const length = heel.distanceTo(clawRoot);
      scaled(
        [heel, arc, mid, clawRoot],
        (t) => shaftRadius * (1 + 0.23 * pow(cos(t * 3 * PI), 4) + 0.25 * (1 - t)),
        Math.max(8, Math.round(length / 4.7))
      );
      const direction = clawRoot.clone().sub(mid).normalize();
      for (const pt of [arc, mid]) {
        seedpod(
          plus(pt, v(0, 1, 0), 1.15),
          direction,
          shaftRadius * 1.12,
          shaftRadius * 1.43,
          blend(derma, scale, 0.25),
          9,
          6
        );
      }
      seedpod(clawRoot, direction, shaftRadius * 1.14, shaftRadius * 1.36, derma, 10, 8);
      const forward = plus(clawRoot, tip.clone().sub(clawRoot), 0.43);
      forward.x += dx * 0.4 + Math.sign(dx) * 2.2;
      forward.y -= 10;
      forward.z += f * 5;
      const high = plus(clawRoot, direction, 1.56);
      const low = plus(tip, v(dx * 0.185 + Math.sign(dx) * 1.5, -dy * 0.33, f * 6));
      rod(
        [high, forward, low, tip],
        (t) => shaftRadius * 0.92 * pow(1 - t, 0.75),
        (t, s) =>
          blend(
            horn,
            0xbdac96,
            0.035 + 0.17 * pow(abs(cos(turn * s + 0.29)), 10) + 0.17 * (1 - t) ** 5
          ),
        10,
        14
      );
    }
  }
  foot(
    v(628, 522, 49),
    v(594, 650, 47),
    v(578, 777, 35),
    [
      [538, 831, 1, -8, 15],
      [596, 857, 1, 4, 36],
      [652, 796, 1, 22, 19],
      [617, 805, -1, 13, 18],
    ],
    1
  );
  foot(
    v(771, 527, -49),
    v(810, 605, -42),
    v(868, 632, -25),
    [
      [805, 679, -1, -22, 18],
      [933, 692, 1, 9, 23],
      [957, 649, 1, 20, 10],
      [919, 659, -1, 15, 12],
    ],
    0.89
  );
  bake('Wren · feet', { roughness: 0.59 });

  // The pericarpel, unopened buds, and mature tunas use the same ribbed
  // spindle with changing proportions. The fruit retains its dry blossom end.
  function spindle(a, b, r, ripe = false) {
    const d = b.clone().sub(a).normalize(),
      basis = axes(d),
      phase = rand() * turn;
    const height = a.distanceTo(b);
    function skin(theta, t) {
      let u = t;
      let width = pow(Math.max(0, sin(Math.min(t * 0.86, 1) * PI)), 0.52) * (0.88 + 0.23 * t);
      if (ripe && t > 0.89) {
        width = mix(0.88, 0, pow((t - 0.89) / 0.11, 1.44));
        u = 0.89 + 0.063 * sin((PI * (t - 0.89)) / 0.11);
      }
      if (!ripe && t > 0.87) width *= sqrt(clamp((1 - t) / 0.13));
      const ripples =
        0.014 * sin(theta * 7 + phase + t * 2) +
        0.011 * sin(theta * 13 - t * 5 + 0.23 * sin(23 * t)) +
        0.003 * sin(theta * 23 + 56 * t + phase);
      const axis = plus(plus(a, d, height * u), basis[0], 0.039 * r * sin(turn * t));
      return plus(axis, radial(basis, theta), r * width * (1 + ripples));
    }
    grid(48, 36, (s, t) => {
      const u = turn * s,
        p = skin(u, t),
        k = 0.5 + 0.22 * sin(7 * u + t * 3) + 0.17 * cos(9 * u - t) + 0.12 * jitter();
      let c = ripe ? blend(0x872638, 0xcb606f, k) : blend(0x4f5e38, 0xd6c272, k);
      if (ripe) {
        c = blend(c, 0x906346, 0.74 - 3 * t + k * 0.31);
        c = blend(c, 0xc19971, (t - 0.86) * 9);
        c = blend(c, 0x83563d, (t - 0.92) * 36);
      } else c = blend(c, 0xa75750, 0.55 * (t - 0.58) * 3);
      return [
        p,
        shade(
          c,
          0.66 +
            0.69 * Math.min(1, 2.1 * t) +
            0.14 * jitter() +
            0.071 * sin(27 * u + 5 * t) * cos(13 * u - 6 * t)
        ),
        0.009 + 0.482 * s,
        0.51 + 0.48 * t,
      ];
    });
    for (let j = 0; j < 3; j++)
      for (let i = 0; i < 7; i++) {
        let angle = (turn * (i + j * 0.51)) / 7,
          t = 0.25 + j * 0.25 + 0.036 * jitter(),
          p = skin(angle, t);
        const dir = plus(radial(basis, angle), d, 0.31).normalize();
        fruitAreole(p, dir, ripe ? 4.8 : 3.9, ripe);
      }
    if (ripe) {
      for (let i = 0; i < 21; i++) {
        const theta = (turn * i) / 21,
          p = skin(theta, 0.918),
          u = radial(basis, theta);
        const tangent = radial(basis, theta + PI / 2),
          w = 9 + 3 * jitter(),
          h = 13 + 7 * jitter();
        const bend = jitter() * 12;
        grid(8, 6, (s, t) => {
          const cross = turn * s;
          const q = plus(
            plus(plus(p, d, sin(t * 1.68) * h), tangent, w * cos(cross) * (1 - t * t) + t * bend),
            u,
            (3 * sin(cross) + 1.5 * jitter()) * (1 - t) - t * t * 7
          );
          return [q, blend(0x69442b, 0xe5c496, rand() * 0.49 + 0.6 * t)];
        });
      }
    }
  }
  spindle(v(1115, 810, -73), v(1313, 679, -96), 62, true);
  spindle(v(1125, 886, -68), v(1357, 810, 11), 69, true);
  const ripe = bake('Opuntia · ripe fruit', { map, roughness: 0.51 });
  // In late summer the blossom sites carry the next cluster of tunas.
  spindle(v(1066, 683, -76), v(1107, 495, -102), 54, true);
  spindle(v(1095, 699, -62), v(1235, 544, 11), 58, true);
  const cluster = bake('Opuntia · upper fruit', { map, roughness: 0.51 });
  function bud(a, b, w) {
    const delta = b.clone().sub(a),
      axis = delta.clone().normalize(),
      basis = axes(axis);
    const base = plus(a, delta, 0.53);
    spindle(a, base, w * 0.72);
    seedpod(plus(a, delta, 0.65), axis, w * 0.84, delta.length() * 0.316, 0xad6546, 20, 17);
    for (let j = 0; j < 3; j++) {
      for (let i = 0; i < 7; i++) {
        const theta = (turn * (i + 0.45 * j)) / 7;
        const u = radial(basis, theta),
          q = radial(basis, theta + PI / 2);
        const tip = 0.63 + j * 0.18 + 0.049 * jitter(),
          root = 0.18 + j * 0.19;
        const width = (0.53 - 0.079 * j) * w;
        const reach = [0.91, 0.67, 0.09][j] + 0.1 * jitter();
        grid(16, 13, (s, t) => {
          const l = mix(root, tip, t),
            c = cos(s * turn);
          const breadth = width * pow(sin(t * PI), 0.66);
          const r = w * (mix(0.42 + j * 0.04, reach, t) + (0.26 + 0.113 * j) * sin(t * PI));
          const p = plus(
            plus(plus(a, delta, l), q, c * breadth),
            u,
            r + sin(turn * s) * 0.14 * breadth - c * c * 0.28 * breadth
          );
          const tint = blend(
            0x525e38,
            0xd8c780,
            0.23 + 0.61 * t + 0.16 * jitter() + 0.22 * cos(21 * c)
          );
          return [
            p,
            blend(tint, 0xae5553, 0.31 * (j - 1) + 0.83 * t * t + 0.36 * c * c),
            0.75 + 0.235 * c,
            0.51 + 0.48 * t,
          ];
        });
      }
    }
  }
  bud(v(1055, 692, -72), v(1078, 488, -107), 39);
  bud(v(1091, 702, -62), v(1125, 532, -39), 29);
  const stalk = v(1089, 712, -50),
    cup = v(1222, 529, 83);
  spindle(stalk, cup, 36);
  const buds = bake('Opuntia · buds and flower base', { map });

  const up = v(0.341, -0.545, 0.785).normalize(),
    basis = axes(up);
  seedpod(cup, up, 38, 22, 0x95632c, 24, 11);
  // Narrow green sepals rising from below the receptacle.
  for (let i = 0; i < 14; i++) {
    const a = (i * turn) / 14;
    const u = radial(basis, a),
      w = radial(basis, a + PI / 2);
    const root = cup.clone().lerp(stalk, 0.34);
    const reach = 52 + 16 * jitter(),
      high = 41 + 15 * jitter();
    grid(12, 10, (s, t) => {
      const b = pow(sin(t * PI), 0.64);
      const p = root.clone().lerp(cup, t);
      p.addScaledVector(w, 16 * b * cos(turn * s));
      p.addScaledVector(u, reach * t + 13 * b + 2 * b * sin(turn * s));
      p.addScaledVector(up, high * t * t);
      return [p, blend(0x736632, 0xdb9c54, t + 0.22 * cos(14 * cos(s * turn)))];
    });
  }
  const core = plus(cup, up, 24);
  for (let j = 0; j < 143; j++) {
    const a = j * 2.39996,
      D = radial(basis, a),
      t = sqrt((j + 1) / 143);
    let l = 78 + 11 * jitter() - 14 * t;
    const p = plus(core, D, 24 * t),
      q = plus(plus(core, up, l), D, 53 * t);
    rod(
      [p, plus(plus(core, up, 0.57 * l), D, 29 * t), q],
      (u) => 1.15 - 0.38 * u,
      (u) => blend(0x744511, 0xfff6c4, u),
      5,
      4
    );
    seedpod(q, plus(up, D, 0.42).normalize(), 2.64, 4.46, rand() < 0.8 ? 0xffd966 : 0xb56b20, 6, 4);
  }
  const stigma = plus(core, up, 95);
  rod(
    [cup, plus(core, up, 51), stigma],
    (t) => 6 - 2 * t,
    (t) => blend(0xc59d46, 0xd0c658, t)
  );
  for (let i = 0; i < 9; i++) {
    const d = radial(basis, (i * turn) / 9);
    seedpod(plus(stigma, d, 6), plus(up, d, 0.54).normalize(), 4.08, 9.1, 0x4b6728);
  }
  const whorl = bake('Opuntia · stamens and stigma', { emissive: 0x240e04 });
  // Every tepal is a closed, cupped shell. Puckers widen toward its outer lip.
  for (let layer = 0; layer < 3; layer++) {
    const n = [8, 7, 6][layer];
    for (let i = 0; i < n; i++) {
      const a = (turn * (i + 0.34 * layer + 0.12 * jitter())) / n;
      const u = radial(basis, a),
        w = radial(basis, a + PI / 2);
      const rise = 97 + 24 * jitter() + 10 * layer;
      const reach = 146 + 19 * jitter() - layer * 29;
      const spread = (73 + 11 * jitter()) * (1 - 0.14 * layer);
      const phase = turn * rand(),
        lip = 11 * jitter(),
        phase2 = turn * rand();
      const rose = rand() * 0.63;
      grid(64, 21, (s, t) => {
        const theta = turn * s,
          c = cos(theta),
          z = sin(theta),
          rim = pow(t, 3.8);
        const pleat = c + 0.055 * sin(7 * c + phase + t * 2);
        const wave = cos(14 * pleat + phase);
        const tooth = abs(sin(28 * pleat + phase2)) - 0.58;
        let h =
          t * (rise + 7 * c) +
          (12 + 5 * layer) * sin(t * PI) +
          rim *
            (lip +
              4.2 * wave -
              30 * c * c +
              5 * sin(6 * c + phase2) +
              1.72 * tooth +
              11 * exp(-c * c * 41));
        let r =
          13 +
          reach * (0.64 * t + 0.36 * t * t) +
          rim * (tooth * 2.2 - 17 * c * c) +
          7 * sin(PI * t);
        let width = spread * (0.22 + 0.76 * sin(PI * t * 0.74) + 0.26 * t);
        const depth =
          3.21 * wave + 0.79 * sin(24 * pleat + phase2) + 0.41 * cos(pleat * 42 + t) - 30 * c * c;
        const k = depth * t + z * 1.7 * pow(sin(PI * t), 0.28);
        const p = plus(
          plus(plus(cup, up, h - 0.7 * k), u, r + 0.74 * k),
          w,
          width * c + 13 * t * t
        );
        const veining = 0.15 * wave + 0.09 * sin(31 * pleat + phase) + 0.073 * jitter();
        let ink = blend(0x753510, 0xf2ad25, t * 0.83 + 0.1 * layer + veining);
        ink = blend(ink, 0xffedb5, -0.26 + 1.12 * t + veining);
        ink = blend(ink, 0xad552d, (0.41 * rose + 0.18 * abs(c)) * pow(t, 8));
        ink = shade(ink, 1 - 0.24 * pow(0.5 + 0.5 * cos(31 * pleat + phase), 5));
        // The recurved sides overlap the next tepal. Darken this narrow fold
        // and the recessed throat, leaving the middle of each lip luminous.
        const fold = 1 - 0.77 * pow(abs(c), 3.2);
        const throat = 0.09 + 1.08 * t * t;
        return [p, shade(ink, fold * throat), 0.75 + 0.231 * c, 0.51 + 0.48 * t];
      });
    }
  }
  const perianth = bake('Opuntia · perianth', { map, roughness: 0.89, emissive: 0x150802 });
  for (const mesh of [whorl, perianth]) {
    const p = mesh.position.set((cup.x - 720) / 230, (543 - cup.y) / 230, cup.z / 230);
    mesh.geometry.translate(-p.x, -p.y, -p.z);
  }
  return (t, season = 'study') => {
    ripe.visible = season !== 'spring';
    cluster.visible = season === 'summer';
    buds.visible = whorl.visible = perianth.visible = !cluster.visible;
    perianth.rotation.z = 0.016 * sin(1.54 * t) + 0.007 * sin(2.41 * t);
    perianth.rotation.x = 0.014 * sin(0.87 * t);
    whorl.rotation.copy(perianth.rotation);
  };
}
