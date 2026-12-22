// Head and bill of a singing cactus wren. The local x axis runs along the bill.
// One unit in this frame is 1/230 of a world unit.
import * as T from 'three/webgpu';
const { sin, cos, exp, sqrt, pow, abs, PI } = Math,
  TAU = 2 * PI;
const V = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z);
const mix = (a, b, t) => a + (b - a) * t;
const clamp = (t) => Math.max(0, Math.min(1, t));
const bell = (x) => exp(-x * x);
function ramp(a, b, t) {
  const f = clamp((t - a) / (b - a));
  return f * f * (3 - 2 * f);
}
const color = (hex, gain = 1) => new T.Color(hex).multiplyScalar(gain);
const tint = (c, gain) => c.clone().multiplyScalar(gain);
function profile(row, t) {
  const x = clamp(t) * (row.length - 1),
    i = Math.floor(x),
    u = x - i;
  const a = row[Math.max(0, i - 1)],
    b = row[i],
    c = row[Math.min(i + 1, row.length - 1)],
    d = row[Math.min(i + 2, row.length - 1)];
  return b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)));
}
// Shared indexed buffers for the fine contour feathers and their barbs.
class Batch {
  p = [];
  c = [];
  i = [];
  grid(n, m, sample) {
    for (let j = 0; j <= n; j++)
      for (let k = 0; k <= m; k++) {
        const [v, c] = sample(j / n, k / m, j, k),
          a = this.p.length / 3;
        this.p.push(v.x, v.y, v.z);
        this.c.push(c.r, c.g, c.b);
        if (j * k) this.i.push(a - m - 2, a - 1, a, a - m - 2, a, a - m - 1);
      }
  }
  mesh(parent, shine = 0) {
    const g = new T.BufferGeometry();
    g.setAttribute('position', new T.Float32BufferAttribute(this.p, 3));
    g.setAttribute('color', new T.Float32BufferAttribute(this.c, 3));
    g.setIndex(this.i);
    g.computeVertexNormals();
    const m = new T.Mesh(
      g,
      new T.MeshPhongMaterial({
        vertexColors: true,
        side: T.DoubleSide,
        shininess: shine || 12,
        specular: shine > 80 ? 0x121112 : shine > 0 ? 0x31343a : 0x0a0908,
      })
    );
    parent.add(m);
    m.castShadow = m.receiveShadow = true;
    return m;
  }
}
function thread(batch, p, q, r, across, width, c) {
  batch.grid(3, 1, (t, a) => [
    p
      .clone()
      .lerp(r, t)
      .lerp(q, 2 * t * (1 - t))
      .addScaledVector(across, (2 * a - 1) * width * (1 - 0.98 * t)),
    tint(c, 0.63 + 0.68 * t),
  ]);
}
const top = [13, 22, 34, 45, 55, 65, 71, 76, 78, 79, 76, 69, 61, 50, 36, 22, -16];
const bottom = [
  -39, -76, -97, -111, -122, -127, -130, -129, -122, -113, -103, -93, -84, -74, -62, -50, -16,
];
const breadth = [43, 58, 69, 74, 78, 82, 85, 87, 88, 87, 85, 82, 77, 69, 57, 38, 0.01];
function skin(s, t) {
  const x = (s + 122) / 288;
  const h = mix(profile(bottom, x), profile(top, x), 0.5 + 0.5 * cos(t));
  const width = profile(breadth, x);
  const throat = ramp(104, 164, s) * bell((h + 54) / 15);
  const forehead = ramp(120, 162, s) * bell((h - 21) / 18);
  const eye = bell((s - 92) / 21) * bell((h - 18) / 18);
  const notch = ramp(102, 161, s) * bell((h + 14) / 21);
  return V(s + 2 * throat + 8 * forehead - 32 * notch, h, sin(t) * (width - 4 * eye - 10 * notch));
}
const distanceFromEye = (p) => Math.hypot((p.x - 92) * 0.9, p.y - 18);
function plumage(p, a, b) {
  const { x: s, y: h } = p;
  // A broken rim of pale feather tips separates the eye from the dark stripe.
  const orbital = distanceFromEye(p);
  if (orbital < 21.5 + 4 * a && h < 39) return b < 0.16 ? 0xab8053 : 0xfff3da;
  const eyebrow = 38 + 6 * bell((s - 88) / 44) - 17 * ramp(97, 165, s) - 13 * ramp(-28, -93, s);
  const stripe = 11.9 * ramp(-100, -28, s) * (1 - 0.52 * ramp(117, 166, s));
  if (s > 106 && h > eyebrow - stripe && a < 0.24 + 0.51 * ramp(107, 157, s))
    return b < 0.48 ? 0x523728 : 0x936b4b;
  if (h > eyebrow + stripe) {
    if (a < 0.27) return 0x392b26;
    if (a < 0.45) return 0x52392a;
    return b > 0.45 ? 0x773c22 : 0x5f3621;
  }
  if (h > eyebrow - stripe) return b < 0.12 ? 0xead7b6 : 0xfffbf0;
  if (h > 10 + 6 * ramp(75, 130, s)) return a < 0.84 ? 0x292122 : 0x533b2d;
  if (s > 117 && h > -23) return a < 0.63 ? 0x39251f : 0xceaf87;
  const cheek = h - (s - 83) * 0.145;
  const malar = bell((cheek + 34) / 9) * ramp(1, 72, s);
  const bib = ramp(-42, -95, h) * ramp(4, 57, s);
  const dark = 0.05 + 0.69 * malar + 0.84 * bib + 0.08 * bell((s - 31) / 50);
  if (a < dark) return b > 0.14 ? 0x201d1c : 0x453632;
  if (s < 23 && h > -33) return b > 0.65 ? 0xd7bfa3 : 0x6e5744;
  if (cheek < -42) return b > 0.16 ? 0xfbf6ed : 0xd5c3a6;
  return b > 0.48 ? 0xf7edda : b > 0.23 ? 0xd7c6ae : 0x867563;
}
function feathers(parent, rand) {
  const f = new Batch();
  f.grid(106, 80, (u, v) => {
    const p = skin(u * 288 - 122, TAU * v);
    return [p, color(plumage(p, 0.83, 0.88), 0.45)];
  });
  for (let j = 0; j < 44; j++) {
    const n = Math.round(60 - 29 * ramp(32, 44, j));
    for (let i = 0; i < n; i++) {
      const s = -76 + 5.55 * (j + rand()),
        t = (TAU * (i + rand())) / n;
      const root = skin(s, t),
        d = distanceFromEye(root);
      if (d < 15 || (s > 130 && root.y > -26 && root.y < 7)) continue;
      const short = ramp(15, 47, d) * (0.35 + 0.65 * ramp(173, 126, s));
      let len = (0.8 + rand() * 0.57) * (9 + short * (14 + 12 * ramp(83, -46, s)));
      const drift =
        ((0.02 + 0.12 * rand() + 0.058 * sin(s * 0.034)) * sin(t) * len) / 30 +
        0.042 * (rand() - 0.5);
      const a = rand(),
        b = rand();
      const surface = (u) => skin(s - u * len, t + u * drift);
      if (distanceFromEye(surface(0.71)) < 16 || distanceFromEye(surface(1)) < 14) len *= 0.34;
      const mid = surface(0.62);
      const along = surface(1).sub(root).normalize();
      const across = skin(s, t + 0.008)
        .sub(root)
        .normalize();
      const normal = along.clone().cross(across).normalize();
      across.crossVectors(normal, along);
      const lift = 2.9 + 4.35 * rand() - 2 * ramp(116, 153, s);
      const width = (3.4 + rand() * 3.7) * (0.55 + 0.45 * ramp(11, 33, d));
      const crown = mid.y > 49;
      const shade = color(plumage(mid, a, b), 0.75 + 0.39 * rand());
      const pale = shade.r > 0.54;
      const base = (u) =>
        surface(u).addScaledVector(normal, -2 + lift * ramp(-0.04, 0.91, u) + 1.9 * sin(PI * u));
      const at = (u, x) => {
        const w = width * pow(Math.max(0.001, sin(PI * clamp(u))), 0.73);
        return base(u)
          .addScaledVector(across, w * x)
          .addScaledVector(normal, -0.3 * w * x * x);
      };
      f.grid(4, 2, (u, v) => {
        const x = v * 2 - 1;
        return [at(u, x), tint(shade, (0.57 + 0.53 * ramp(0, 0.64, u)) * (1.26 - 0.54 * abs(x)))];
      });
      const count = 8 + Math.floor(6 * rand());
      for (let k = 0; k < count; k++) {
        const sign = k % 2 ? 1 : -1;
        const x = sign * (0.24 + rand() * 1.14);
        const u = rand() * 0.58,
          end = 0.84 + rand() * 0.42;
        const p = at(u, x * 0.22),
          q = at((u + end) * 0.5, x),
          r = base(end);
        const tip = rand() * 0.79;
        r.addScaledVector(across, x * width * tip).addScaledVector(normal, rand() * 2.7 - 0.4);
        p.addScaledVector(normal, 0.63);
        q.addScaledVector(normal, 0.93);
        const streak = rand();
        const filament =
          streak < 0.057 && !pale
            ? color(crown ? 0xe1a363 : 0xfadfbb)
            : tint(shade, 0.49 + 1.19 * rand());
        thread(f, p, q, r, across, 0.23 + 0.45 * rand(), filament);
      }
    }
  }

  // Fine, largely independent strands lift away from the curved contour feathers.
  for (let i = 0; i < 9280; i++) {
    const t = TAU * rand(),
      s = -76 + rand() * 229;
    const root = skin(s, t),
      d = distanceFromEye(root);
    const short = ramp(7, 54, d) * (0.45 + 0.55 * ramp(154, 90, s));
    const len = (9 + short * (14 + 15 * rand())) * (0.56 + 0.68 * rand());
    const drift = ((0.02 + 0.13 * rand()) * sin(t) * len) / 32 + 0.063 * (rand() - 0.5);
    const tip = skin(s - len, t + drift),
      mid = skin(s - len * 0.47, t + drift * 0.44);
    if (d < 19 || distanceFromEye(tip) < 17 || distanceFromEye(mid) < 16) continue;
    const across = skin(s, t + 0.012)
      .sub(root)
      .normalize();
    const normal = tip.clone().sub(root).cross(across).normalize();
    const height = 3.8 + rand() * 5.4;
    const arc = rand() * 3.1;
    const hue = plumage(mid, rand(), rand());
    const c = color(rand() > 0.92 ? 0xdbc39f : hue, 0.54 + rand() * 0.91);
    root.addScaledVector(normal, 0.83);
    mid.addScaledVector(normal, height + arc);
    tip.addScaledVector(normal, height + arc * 1.15);
    tip.addScaledVector(across, (rand() - 0.5) * 3.5);
    thread(f, root, mid, tip, across, 0.18 + rand() * 0.393, c);
  }
  for (let j = 0; j < 1030; j++) {
    const s = -47 + 166 * rand(),
      t = (rand() - 0.5) * 1.77;
    const root = skin(s, t);
    const out = V(0.05, cos(t), sin(t)).normalize();
    const across = V(0, -sin(t), cos(t));
    const len = 15 + rand() * 27;
    const tip = skin(s - len, t + sin(t) * 0.068);
    const mid = root.clone().lerp(tip, 0.59);
    mid.addScaledVector(out, 8 + rand() * 6);
    tip.addScaledVector(out, 7 + rand() * 10);
    tip.addScaledVector(across, rand() * 4 - 2);
    const tint = color(plumage(root, rand(), rand()), 0.46 + rand() * 0.85);
    thread(f, root, mid, tip, across, 0.38 + rand() * 0.59, tint);
  }
  f.mesh(parent).name = 'Crown and throat';
}

function eye(parent, side, rand) {
  const globe = new T.Group();
  globe.name = side > 0 ? 'Near eye' : 'Far eye';
  globe.position.set(92, 18, side * 69.1);
  globe.scale.set(1.04, 1.07, 1.02);
  globe.rotation.order = 'ZYX';
  globe.rotation.z = -0.255;
  globe.rotation.y = side === 1 ? 0.406 : PI - 0.406;
  globe.rotation.x = -0.285 * side;
  parent.add(globe);
  const ring = new Batch(),
    iris = new Batch();
  const rim = (u, theta) => {
    const x = cos(theta),
      y = sin(theta),
      wave = 0.23 * sin(43 * theta) + 0.12 * sin(67 * theta);
    const breadth = 16.7 + 8 * u + wave;
    return V(
      breadth * x,
      breadth * 0.862 * y,
      6 + 1.62 * bell((u - 0.23) / 0.154) - 9 * u * u + wave
    );
  };
  ring.grid(12, 116, (u, t) => {
    const theta = TAU * t;
    const c = u < 0.12 ? 0x211615 : u < 0.43 ? 0xb19b7f : u < 0.82 ? 0xffeac8 : 0x9d7045;
    return [rim(u, theta), color(c, 0.73 + 0.24 * cos(37 * theta) + 0.48 * rand())];
  });
  for (let k = 0; k < 153; k++) {
    const theta = (k * TAU) / 153 + rand() * 0.026;
    const p = rim(0.21, theta),
      q = rim(0.57, theta),
      r = rim(1, theta);
    r.z += 6 + rand() * 6;
    r.x -= side * (1 + rand() * 5);
    r.y += cos(theta * 31) * 2;
    const c = sin(theta) < 0 && rand() < 0.81 ? 0xf6e8d3 : rand() > 0.31 ? 0x392519 : 0xab7e57;
    thread(ring, p, q, r, V(-sin(theta), cos(theta), 0), 0.24 + rand() * 0.57, color(c));
  }
  const label = side > 0 ? 'Right' : 'Left';
  ring.mesh(globe).name = label + ' orbital ring';
  const lens = (r, theta) => V(17.3 * r * cos(theta), 15 * r * sin(theta), 6.3 + 6 * (1 - r * r));
  iris.grid(26, 94, (u, t) => {
    const theta = t * TAU,
      p = lens(u, theta);
    let c =
      u < 0.683
        ? color(0x070609)
        : color(
            0x823a1b,
            (0.69 - 0.52 * sin(theta) + 0.16 * cos(theta * 39 + u * 2)) *
              (0.62 + 0.64 * rand()) *
              (1 - 0.93 * ramp(0.76, 0.98, u))
          );
    c.lerp(color(0x939aa3), 0.05 * bell((p.y - 7 - 0.014 * p.x * p.x) / 3.5));
    return [p, c];
  });
  iris.mesh(globe, 135).name = label + ' iris and pupil';
  let reflection = 0;
  // Fit the sky reflection to the same paraboloid as the cornea. The
  // raised membrane must be able to pass entirely in front of it.
  for (const [x, y, r] of [
    [-4.25, 4.25, 4.18],
    [1.48, 6.48, 0.96],
    [5.8, 3.6, 0.54],
  ]) {
    const patch = new T.RingGeometry(0, 1, 24, 4);
    const pos = patch.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const u = pos.getX(i),
        v = pos.getY(i);
      const px = x * side + r * (1.11 * u + 0.17 * side * v);
      const py = y + r * (0.92 * v - 0.12 * u * u);
      pos.setXYZ(i, px, py, 12.44 - 6 * ((px / 17.3) ** 2 + (py / 15) ** 2));
    }
    patch.computeVertexNormals();
    const light = new T.Mesh(patch, new T.MeshBasicMaterial({ color: 0xfffef5 }));
    light.name = label + ' catchlight ' + ++reflection;
    globe.add(light);
  }
  // The nictitating membrane draws across the cornea from the bill side.
  const membrane = new Batch();
  membrane.grid(24, 36, (u, v) => [lens(u, TAU * v), color(u > 0.95 ? 0x6b5444 : 0x918571)]);
  const lid = membrane.mesh(globe);
  lid.name = 'Nictitating membrane';
  lid.castShadow = false;
  lid.frustumCulled = false;
  lid.visible = false;
  const pos = lid.geometry.attributes.position;
  let previous = -1;
  return (blink) => {
    if (blink === previous) return;
    previous = blink;
    lid.visible = blink > 0.001;
    if (!lid.visible) return;
    for (let i = 0; i <= 24; i++)
      for (let j = 0; j <= 36; j++) {
        const u = i / 24;
        const x = 1 - 2 * blink * u,
          y = (j / 18 - 1) * sqrt(Math.max(0, 1 - x * x));
        pos.setXYZ(i * 37 + j, side * 17.35 * x, 15.1 * y, 15.3 - 6 * (x * x + y * y));
      }
    pos.needsUpdate = true;
    lid.geometry.computeVertexNormals();
  };
}

function bill(parent, rand) {
  const upper = new Batch();
  const upperH = (s) => profile([16, 24, 30, 33, 34, 33, 29, 24, 17, 5], (s - 130) / 180);
  const edge = (s) => profile([-20, -11, 0, 9, 15, 18, 18, 16, 12, 5], (s - 130) / 180);
  const width = (s) => profile([43, 34, 26, 20, 15, 11, 8, 5, 3, 0.24], (s - 130) / 180);
  function shell(s, t, h, y, w, lower) {
    const z = sin(t),
      q = cos(t);
    const v = y + (h - y) * (q > 0 ? pow(q, 1.25) : 0.46 * q * q);
    const shine = bell((abs(z) - 0.48) / 0.101);
    let c = q < 0 ? color(s < 185 ? 0x6d2c22 : 0x341d18) : color(lower ? 0x624e4d : 0x2c2725);
    if (q >= 0) {
      c.lerp(color(0x979599), 0.59 * shine + 0.12 * bell(z / 0.24));
      c.multiplyScalar(
        0.84 +
          0.18 * cos(35 * t) +
          0.1 * sin(0.13 * s + 56 * t) +
          0.09 * sin(131 * t + 0.03 * s) +
          0.039 * cos(s * 1.74 + t * 88)
      );
    }
    // Narrow horn-coloured cutting edges separate the two jaws
    // from the dark recess of the open mouth.
    if (abs(q) < (lower ? 0.23 : 0.17)) c = color(s < 188 ? 0xf7ce94 : lower ? 0xdcb699 : 0xa48e82);
    return [V(s, v, w * z), c];
  }
  upper.grid(70, 68, (u, v) => {
    const s = 130 + 180 * u;
    return shell(s, v * TAU, upperH(s), edge(s), width(s), false);
  });
  for (const side of [-1, 1]) {
    upper.grid(12, 42, (r, u) => {
      const s = 187 + 8.4 * r * cos(u * TAU),
        q = 0.677 + 0.128 * r * sin(u * TAU);
      const [p] = shell(s, side * Math.acos(q), upperH(s), edge(s), width(s), false);
      const height = 0.49 + 1.1 * bell((r - 0.84) / 0.124);
      p.z += height * side;
      p.y += height * 0.52;
      return [p, color(r < 0.72 ? 0x160d0a : r < 0.92 ? 0x9a7960 : 0x68503b)];
    });
  }
  upper.mesh(parent, 41).name = 'Upper bill and nares';
  const whiskers = new Batch();
  for (const side of [-1, 1]) {
    for (let i = 0; i < 101; i++) {
      const s = 120 + rand() * 27;
      const angle = 0.55 + rand() * 0.91;
      const p = skin(s, angle * side);
      if (p.y < -9) continue;
      const n = V(0.62, cos(angle), side * sin(angle)).normalize();
      const q = p.clone().addScaledVector(n, 8.8);
      const r = p.clone().addScaledVector(n, 5 + rand() * 9);
      r.x += rand() * 14 + 3;
      r.y -= rand() * 10;
      thread(
        whiskers,
        p,
        q,
        r,
        V(0, 1, 0),
        0.29 + 0.65 * rand(),
        color(rand() < 0.58 ? 0x423022 : 0xf6e5c8)
      );
    }
  }

  for (const side of [-1, 1])
    for (let i = 0; i < 370; i++) {
      const s = 129 + rand() * 36,
        angle = 1.69 + rand() * 0.81;
      const p = skin(s, side * angle);
      if (p.y > -32) continue;
      const v = V(0.45 + rand() * 0.71, -0.38 + rand() * 0.94, side * sin(angle)).normalize();
      const q = p.clone().addScaledVector(v, 11);
      const r = p.clone().addScaledVector(v, 6 + rand() * 11);
      q.y += 0.5;
      r.x += rand() * 5 - 6;
      const stripe = V(0.5, -sin(angle), -side * cos(angle)).normalize();
      thread(
        whiskers,
        p,
        q,
        r,
        stripe,
        0.28 + rand() * 0.76,
        color(rand() > 0.27 ? 0xe1cfb3 : 0x312723)
      );
    }

  // Short pale barbs fan out over the rictus and meet the bristles of the chin.
  for (const side of [-1, 1])
    for (let i = 0; i < 871; i++) {
      const th = 1.03 + rand() * 1.42;
      const s = 111 + rand() * 38;
      const p = skin(s, side * th);
      if (p.y > 22 || p.y < -49 || distanceFromEye(p) < 15) continue;
      const n = V(0.51, cos(th), side * sin(th)).normalize();
      const q = p.clone().addScaledVector(n, 5.1);
      const r = p.clone().addScaledVector(n, 7 + rand() * 3.8);
      r.x -= 1 + rand() * 11;
      r.y -= rand() * 5.6 - 2.7;
      const stripe = V(0.32, -sin(th), side * cos(th)).normalize();
      thread(
        whiskers,
        p,
        q,
        r,
        stripe,
        0.25 + rand() * 0.67,
        color(rand() > 0.38 ? 0xeadbc6 : 0x372e2a)
      );
    }
  whiskers.mesh(parent).name = 'Rictal bristles';
  function mandible(open) {
    const batch = new Batch();
    const jaw = (u) => {
      const x = 130 + u * (open ? 152 : 175);
      const top = open
        ? profile([-18, -21, -25, -27, -30, -34, -40, -46, -55, -65], u)
        : edge(x) + 0.49;
      const bottom = open
        ? profile([-53, -49, -43, -41, -42, -45, -50, -55, -61, -65], u)
        : top - profile([32, 23, 18, 15, 13, 10, 8, 6, 4, 0.65], u);
      const w = profile([43, 34, 24, 19, 14, 11, 8, 5, 3, 0.28], u);
      return { x, top, bottom, w };
    };
    batch.grid(59, 56, (u, v) => {
      const { x, top, bottom, w } = jaw(u);
      return shell(x, TAU * v, bottom, top, w, true);
    });
    batch.grid(34, 22, (u, v) => {
      const { x, top, w } = jaw(0.333 * u),
        theta = v * TAU;
      return [
        V(
          x,
          top + (open ? 1 + 2.9 * pow(u, 3) : 1) + 5.8 * cos(theta) * pow(1 - u, 0.63),
          0.78 * w * sin(theta) * (1 - u)
        ),
        color(0xdc8976, 0.72 + 0.55 * u + 0.16 * cos(theta)),
      ];
    });
    // Recessed, tapered web at the commissures.
    for (const side of [-1, 1]) {
      batch.grid(26, 18, (u, v) => {
        const { x, top, w } = jaw((0.163 + 0.267 * (v - 0.53) ** 2 + 0.013 * v) * u);
        return [
          V(x + v * 3.3, mix(top - 1, edge(x) + 2, v), side * w * (0.99 - 0.76 * u)),
          color(
            0x702f28,
            0.25 + 1.11 * u * u + 0.14 * sin(v * PI) + 0.16 * cos(u * 19 + sin(v * 16))
          ),
        ];
      });
    }
    return batch;
  }
  const closed = mandible(false),
    singing = mandible(true);
  const lower = singing.mesh(parent, 28);
  lower.name = 'Lower bill and tongue';
  lower.frustumCulled = false;
  const position = lower.geometry.attributes.position;
  const from = new Float32Array(closed.p),
    to = new Float32Array(singing.p);
  let prev = 1;
  return (open) => {
    if (prev === open) return;
    prev = open;
    for (let i = 0; i < from.length; i++) position.array[i] = mix(from[i], to[i], open);
    position.needsUpdate = true;
    lower.geometry.computeVertexNormals();
  };
}

export function head(parent) {
  let seed = 18021997;
  const rand = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const frame = new T.Group();
  frame.position.set(240 / 230, 349 / 230, 0);
  frame.scale.setScalar(1 / 230);
  frame.rotation.z = PI / 6;
  parent.add(frame);
  feathers(frame, rand);
  const eyes = [eye(frame, 1, rand), eye(frame, -1, rand)];
  const beak = bill(frame, rand);
  return function update(time, gape = 1, blink = 0) {
    beak(clamp(gape));
    for (const f of eyes) f(clamp(blink));
  };
}
