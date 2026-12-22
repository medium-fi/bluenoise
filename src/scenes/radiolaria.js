import * as T from 'three/webgpu';
import {
  vec3,
  mx_noise_float,
  positionLocal,
  normalView,
  cameraProjectionMatrix,
  screenSize,
  smoothstep,
} from 'three/tsl';
import { ConvexHull } from 'three/addons/math/ConvexHull.js';

const { sin, cos, sqrt, PI } = Math;
const tau = 2 * PI;
const V = (x, y, z) => new T.Vector3(x, y, z);

// A shared control mesh for the lips of the pores, crests, spines and beams.
// One Catmull-Clark pass. A face point and two shared edge points turn each corner
// into a quad. Interpolate the depth shading along with the positions.
function silica() {
  const vertices = [],
    faces = [];
  function point(p, tone) {
    vertices.push(p.x, p.y, p.z, tone);
    return vertices.length / 4 - 1;
  }
  function strip(a, b) {
    for (let i = 0; i < a.length; i++) {
      const j = (i + 1) % a.length;
      faces.push([a[i], a[j], b[j], b[i]]);
    }
  }
  function finish() {
    const n = vertices.length / 4;
    const degree = new Uint8Array(n);
    const edges = new Map();
    // Each edge belongs to two faces. Count before allocating so a change
    // in the number of pores cannot overrun the subdivision buffer.
    const sidesTotal = faces.reduce((sum, face) => sum + face.length, 0);
    const pos = new Float32Array(4 * (n + faces.length + sidesTotal / 2));
    const index = new Uint32Array(6 * sidesTotal);
    let write = 0;
    let count = n;
    for (const face of faces) {
      const center = count++;
      for (const a of face)
        for (let k = 0; k < 4; k++) pos[4 * center + k] += vertices[4 * a + k] / face.length;
      const sides = [];
      for (let i = 0; i < face.length; i++) {
        const a = face[i],
          b = face[(i + 1) % face.length];
        const key = Math.min(a, b) * n + Math.max(a, b);
        let edge = edges.get(key);
        if (edge === undefined) {
          edge = count++;
          edges.set(key, edge);
          for (let k = 0; k < 4; k++)
            pos[4 * edge + k] = (vertices[4 * a + k] + vertices[4 * b + k]) * 0.25;
        }
        sides.push(edge);
        degree[a]++;
        for (let k = 0; k < 4; k++) {
          const f = pos[4 * center + k];
          pos[4 * edge + k] += 0.25 * f;
          pos[4 * a + k] += f + vertices[4 * b + k];
        }
      }
      for (let i = 0; i < face.length; i++) {
        index[write++] = face[i];
        index[write++] = sides[i];
        index[write++] = center;
        index[write++] = face[i];
        index[write++] = center;
        index[write++] = sides[(i + face.length - 1) % face.length];
      }
    }
    const xyz = new Float32Array(count * 3),
      rgb = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      if (i < n) {
        // Average the face points and one-ring neighbours of the old vertex.
        const d = degree[i];
        for (let k = 4 * i; k < 4 * i + 4; k++)
          pos[k] = (1 - 2 / d) * vertices[k] + pos[k] / (d * d);
      }
      for (let k = 0; k < 3; k++) xyz[3 * i + k] = pos[4 * i + k];
      const tone = pos[4 * i + 3];
      rgb[3 * i] = tone;
      rgb[3 * i + 1] = tone * 0.976;
      rgb[3 * i + 2] = tone * 0.919;
    }
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.BufferAttribute(xyz, 3));
    geometry.setAttribute('color', new T.BufferAttribute(rgb, 3));
    geometry.setIndex(new T.BufferAttribute(index, 1));
    geometry.computeVertexNormals();
    return geometry;
  }
  return { point, strip, cap: (ring) => faces.push(ring), finish };
}

// Pore centres repel on the sphere. Keep a triangle of pores around each
// primary ray, so the three ribs of its root meet at the same axis on all
// three shells. The hull's dual gives a trivalent network without a seam.
function network(count, rays, random) {
  const pitch = sqrt((4 * PI) / (count * 0.866));
  const sites = [],
    pin = new Map();
  for (const { axis, tangent } of rays) {
    const flank = V().crossVectors(axis, tangent);
    for (let k = 0; k < 3; k++) {
      const a = (tau * k) / 3;
      const p = axis
        .clone()
        .addScaledVector(tangent, 0.61 * pitch * cos(a))
        .addScaledVector(flank, 0.61 * pitch * sin(a))
        .normalize();
      sites.push(p);
      pin.set(p, axis);
    }
  }
  const fixed = sites.length;
  for (let i = 0; i < count; i++) {
    const y = (2 * i + 1) / count - 1,
      r = sqrt(1 - y * y),
      a = i * 2.39996323;
    const p = V(r * cos(a), y, r * sin(a));
    if (rays.every(({ axis }) => p.dot(axis) < cos(1.02 * pitch))) sites.push(p);
  }
  const push = V();
  for (let j = 0; j < 30; j++) {
    for (let i = fixed; i < sites.length; i++) {
      const p = sites[i];
      for (const q of sites) {
        const d2 = q.distanceToSquared(p);
        if (d2 > 1.32 * pitch * pitch || d2 === 0) continue;
        p.addScaledVector(push.subVectors(p, q), 0.12 * ((1.15 * pitch) / sqrt(d2) - 1));
      }
      p.normalize();
    }
  }
  for (const p of sites.slice(fixed)) {
    p.addScaledVector(V(random() - 0.5, random() - 0.5, random() - 0.5), 0.092 * pitch).normalize();
  }
  const { faces } = new ConvexHull().setFromPoints(sites);
  const cells = new Map(),
    nodes = new Map();
  for (const f of faces) {
    const e = f.edge,
      tri = [e, e.next, e.prev];
    const ray = pin.get(e.head().point);
    const axis = ray && tri.every((t) => pin.get(t.head().point) === ray) ? ray : null;
    const dir = axis ?? f.normal.clone().lerp(f.midpoint, 0.52).normalize();
    nodes.set(f, { dir, axis, tri });
    for (const t of tri) cells.set(t.head().point, t);
  }
  return { pitch, cells, nodes };
}

// An interpretation of Actinomma. Opposing rays, three nested shells
// and twelve continuous supports follow Nakaseko's A. yosii (1959).
function skeleton() {
  const { point, strip, cap, finish } = silica();
  let seed = 9711;
  const random = () => (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
  const vary = (a) => 1 + a * (2 * random() - 1);
  const rays = [],
    gold = (1 + sqrt(5)) / 2;
  for (const s of [-1, 1]) {
    for (const v of [V(0, 1, s * gold), V(1, s * gold, 0), V(gold, 0, s)]) {
      const pole = v
        .normalize()
        .add(V(random() - 0.5, random() - 0.5, random() - 0.5).multiplyScalar(0.082))
        .normalize();
      for (const sign of [-1, 1]) {
        const axis = pole.clone().multiplyScalar(sign);
        const tangent = V()
          .crossVectors(axis, V(1, 0, 0))
          .normalize()
          .applyAxisAngle(axis, tau * random());
        rays.push({ axis, tangent });
      }
    }
  }

  // Corrugations span several pores. All parts of a junction share the same
  // ridge height, even across the boundary between two different cells.
  function level(p, r) {
    return (
      r *
      (1 +
        0.015 * sin(5 * p.x + 2 * p.y) * cos(4 * p.z) +
        0.008 * sin(14 * p.y - 6 * p.z) * sin(10 * p.x + 2 * p.z))
    );
  }
  function spine({ axis, dir, base, top, offsets }, step) {
    const major = !!axis;
    const length = major ? base * 0.517 * vary(0.14) : step * (0.139 + 0.439 * random() ** 2);
    const width = major ? step * 0.409 * vary(0.12) : step * 0.091 * vary(0.26);
    const lean = offsets[0]
      .clone()
      .multiplyScalar(length * (major ? 0.059 : 0.19) * (random() - 0.5));
    let prev = top;
    if (major) {
      // Three flanges run out along the ribs of the lattice. Extra control
      // points between them keep the long flutes open after subdivision.
      const section = (s, w, g, tone) => {
        const p = dir
          .clone()
          .multiplyScalar(base + length * s)
          .addScaledVector(lean, s * s);
        const next = [];
        for (let i = 0; i < 6; i++) {
          const a = offsets[i],
            b = offsets[(i + 1) % 6];
          next.push(
            point(
              p.clone().addScaledVector(a, width * w * (i % 2 ? g : 1)),
              tone * (i % 2 ? 0.23 : 1.06)
            )
          );
          const between = a.clone().add(b).normalize();
          next.push(
            point(p.clone().addScaledVector(between, width * w * (g + 0.087)), tone * 0.49)
          );
        }
        if (prev === top) {
          for (let i = 0; i < 6; i++) {
            const j = (i + 1) % 6;
            cap([prev[i], prev[j], next[2 * j], next[2 * i + 1], next[2 * i]]);
          }
        } else strip(prev, next);
        prev = next;
      };
      section(0.065, 0.83, 0.44, 0.98);
      section(0.15, 0.905, 0.31, 0.99);
      section(0.38, 0.85, 0.275, 0.99);
      section(0.67, 0.68, 0.27, 0.91);
      section(0.87, 0.425, 0.31, 0.84);
      section(0.98, 0.15, 0.38, 0.71);
      section(1, 0.027, 0.56, 0.64);
    } else {
      for (const [s, w, tone] of [
        [0.31, 1, 0.79],
        [0.73, 0.49, 0.92],
        [1, 0.047, 0.64],
      ]) {
        const p = dir
          .clone()
          .multiplyScalar(base + length * s)
          .addScaledVector(lean, s * s);
        const next = offsets.map((v, i) =>
          point(p.clone().addScaledVector(v, width * w * (i % 2 ? 0.58 : 1)), tone)
        );
        strip(prev, next);
        prev = next;
      }
    }
    cap(prev);
  }
  function shell(r, count, layer) {
    const outer = layer === 'cortex',
      inner = layer === 'core';
    const { pitch, cells, nodes } = network(count, rays, random);
    const step = pitch * r;
    const wall = step * (outer ? 0.385 : 0.216);
    const albedo = outer ? 1.09 : inner ? 0.23 : 0.385;
    const corners = new Map(),
      edges = new Map(),
      sockets = new Map();
    for (const node of nodes.values()) {
      const { axis, dir, tri } = node;
      const thorn = outer && !axis && random() < 0.68;
      const base = level(dir, r) + step * (random() - 0.5) * 0.065;
      const top = [],
        bottom = [],
        offsets = [];
      function mark(direction, k) {
        const n = dir.clone().lerp(direction, k).normalize();
        offsets.push(n.clone().addScaledVector(dir, -dir.dot(n)).normalize());
        const lift = axis ? 0.078 : thorn ? 0.03 : 0;
        const a = point(n.clone().multiplyScalar(base + step * lift), albedo * vary(0.073));
        const b = point(n.clone().multiplyScalar(base - wall), albedo * 0.082);
        top.push(a);
        bottom.push(b);
        return { a, b, n };
      }
      for (const e of tri) {
        edges.set(e, mark(nodes.get(e.twin.face).dir, axis ? 0.433 : 0.22));
        corners.set(e, mark(e.head().point, axis ? 0.209 : 0.14));
      }
      Object.assign(node, { base, top, bottom, offsets });
      if (axis) sockets.set(axis, node);
      if (outer && (thorn || axis)) spine(node, step);
      else if (!axis) cap(top);
      if (!axis || inner) cap(bottom.slice().reverse());
    }
    // Follow the polygon around each opening. Roll its hexagonal rim over
    // a rounded throat and back into the shadow of the underside.
    for (const [center, first] of cells) {
      let edge = first;
      const loop = [];
      do {
        loop.push(edges.get(edge.next), corners.get(edge), edges.get(edge));
        edge = edge.twin.prev;
      } while (edge !== first);
      const bore = (outer ? 0.302 : 0.36) * pitch * vary(outer ? 0.137 : 0.11);
      const poles = loop.map(({ n }) => {
        const tangent = n.clone().addScaledVector(center, -center.dot(n));
        return center
          .clone()
          .add(tangent.setLength(Math.min(bore, tangent.length() * 0.84)))
          .normalize();
      });
      let prev = loop.map((p) => p.a);
      function ring(f, depth, tone) {
        const row = loop.map(({ n }, i) => {
          const p = n.clone().lerp(poles[i], f).normalize();
          return point(p.clone().multiplyScalar(level(p, r) - depth * wall), albedo * tone);
        });
        strip(prev, row);
        prev = row;
      }
      if (outer) ring(0.46, 0.093, 0.895);
      ring(0.87, 0.211, 0.64);
      ring(1.095, 0.52, 0.108);
      ring(1.17, 0.84, 0.046);
      strip(
        prev,
        loop.map((p) => p.b)
      );
    }
    return sockets;
  }
  const cortex = shell(1.42, 310, 'cortex');
  const middle = shell(0.52, 123, 'middle');
  const core = shell(0.239, 65, 'core');
  // Slender continuation of each spine through both intervening spaces.
  function beam(inside, outside, width) {
    const { axis, offsets, base } = inside;
    // Start each beam at the nearest matching rib on the next sphere.
    const ends = outside.offsets;
    let best = 0;
    for (let i = 1; i < 6; i++) if (ends[i].dot(offsets[0]) > ends[best].dot(offsets[0])) best = i;
    let row = inside.top;
    for (const fraction of [0.11, 0.84]) {
      const p = axis.clone().multiplyScalar(base + (outside.base - base) * fraction);
      const next = offsets.map((t) => point(p.clone().addScaledVector(t, width), 0.36));
      strip(row, next);
      row = next;
    }
    strip(
      row,
      row.map((_, i) => outside.bottom[(i + best) % 6])
    );
  }
  for (const { axis } of rays) {
    beam(core.get(axis), middle.get(axis), 0.011);
    beam(middle.get(axis), cortex.get(axis), 0.018);
  }
  return finish();
}

export function radiolaria() {
  const scene = new T.Scene();
  scene.background = new T.Color(0xffffff);
  const width = 6.36,
    height = width * 0.75;
  const camera = new T.OrthographicCamera(-width / 2, width / 2, height / 2, -height / 2, 0.1, 40);
  camera.position.set(0, 0, 10);
  camera.lookAt(0, 0, 0);
  const ambient = new T.HemisphereLight(0xfffdf6, 0xb4b2b8, 0.47);
  const light = new T.DirectionalLight(0xfff7ef, 3.78);
  light.castShadow = true;
  light.shadow.mapSize.set(2048, 2048);
  light.shadow.bias = -0.00006;
  light.position.set(-3.9, 4.3, 7.4);
  Object.assign(light.shadow.camera, {
    left: -2.38,
    right: 2.38,
    top: 2.38,
    bottom: -2.38,
    near: 5.7,
    far: 12,
  });
  light.shadow.camera.updateProjectionMatrix();
  light.shadow.normalBias = 0.002;
  light.shadow.radius = 1.72;
  const rim = new T.DirectionalLight(0xe4eeff, 2.32);
  rim.position.set(3, 2.45, -3.65);
  const fill = new T.DirectionalLight(0xfff9ef, 0.58);
  fill.position.set(0.8, -1.6, 4);
  // Turn the specimen under fixed microscope lighting when orbiting.
  const rig = new T.Group();
  rig.add(light, rim, fill);
  scene.add(rig, ambient);
  scene.onBeforeRender = (_, world, eye) => {
    rig.quaternion.copy(eye.quaternion);
    rig.updateMatrixWorld(true);
  };

  // Fine surface pits stay fixed to the silica. Fade them out as their
  // spacing falls below the resolution of the image sent to the stippler.
  const material = new T.MeshStandardNodeMaterial({ vertexColors: true, roughness: 0.8 });
  const magnification = cameraProjectionMatrix[1].y.mul(screenSize.y);
  const grit = mx_noise_float(positionLocal.mul(89));
  const dent = smoothstep(0.37, 0.67, grit).mul(0.399);
  const grain = grit
    .mul(0.125)
    .add(dent)
    .mul(smoothstep(290, 820, magnification));
  const variation = mx_noise_float(positionLocal.mul(16)).mul(0.103);
  const edge = normalView.z.abs().oneMinus().pow(3).mul(0.4);
  material.colorNode = vec3(variation.add(1.03).sub(grain).sub(edge));
  const model = new T.Mesh(skeleton(), material);
  model.castShadow = model.receiveShadow = true;
  scene.add(model);
  model.name = 'Radiolaria';
  const opening = new T.Quaternion().setFromEuler(new T.Euler(1.385, -1.186, 2.325));
  function update(t) {
    const a = (tau * t) / 76;
    model.rotation.set(0.17 * sin(2 * a), a, 0.11 * sin(a));
    model.quaternion.multiply(opening);
    model.position.y = 0.019 * sin(2 * a);
  }
  return { scene, camera, update };
}
