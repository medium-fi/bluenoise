import * as T from 'three/webgpu';
import { body } from './wren/body.js';
import { head } from './wren/head.js';
import { flight } from './wren/flight.js';
import { perch } from './wren/perch.js';

const { sin, cos, exp } = Math;
const clip = (v) => Math.max(0, Math.min(1, v));
const smooth = (v) => clip(v) ** 2 * (3 - 2 * clip(v));
const vec = (...args) => new T.Vector3(...args);
function pivot(parent, name, x = 0, y = 0, z = 0) {
  const bone = new T.Group();
  bone.position.set(x, y, z);
  bone.name = name;
  parent.add(bone);
  const tissue = new T.Group();
  tissue.position.set(-x, -y, -z);
  bone.add(tissue);
  return [bone, tissue];
}
// Relative shape keys keep the soft throat attached to the moving skull.
// The bird shifts weight above the hocks. The feet stay planted.
function bindNeck(group, attachment, fold) {
  const influences = [];
  group.traverse((m) => {
    if (!m.isMesh || m.name === 'Tibial tract') return;
    const g = m.geometry,
      P = g.attributes.position;
    const keys = [0, 1, 2, 3].map(() => new Float32Array(P.count * 3));
    for (let i = 0; i < P.count; i++) {
      const x = P.getX(i),
        y = P.getY(i),
        z = P.getZ(i);
      const blend = smooth((x + 0.85 * y - 1.28) / 1.13);
      const h = x - attachment.position.x,
        v = y - attachment.position.y;
      const throat = exp(-4 * (x - 0.91) ** 2 - 2 * (y - 0.75) ** 2);
      const abdomen = exp(-5 * (y - 0.14) ** 2 - 2.3 * (x + 0.13) ** 2);
      const k = i * 3;
      keys[0][k] = throat * 0.051;
      keys[0][k + 1] = -throat * 0.024 - abdomen * 0.019;
      keys[0][k + 2] = z * (throat * 0.116 + abdomen * 0.034);
      keys[1][k] = -v * blend;
      keys[1][k + 1] = h * blend;
      keys[2][k] = z * blend;
      keys[2][k + 2] = -h * blend;
      // Keep the back tangent to the tail through its full arc.
      const rump = smooth((-0.58 - x) / 0.86);
      keys[3][k + 1] = -0.371 * rump;
      keys[3][k] = -0.079 * rump;
    }
    // The free ends of the undertail coverts also turn with the fan.
    if (m === fold.coverts) {
      for (let j = 0; j < fold.bend.length; j++) keys[3][j] += fold.bend[j];
      const zero = new T.BufferAttribute(new Float32Array(P.count * 3), 3);
      g.morphAttributes.normal = [zero, zero, zero, fold.tilt];
    }
    g.morphTargetsRelative = true;
    g.morphAttributes.position = keys.map((a) => new T.BufferAttribute(a, 3));
    m.updateMorphTargets();
    influences.push(m.morphTargetInfluences);
  });
  return (breath, pitch, yaw, rest) => {
    for (const a of influences) {
      a[0] = breath;
      a[1] = pitch;
      a[2] = yaw;
      a[3] = rest;
    }
  };
}
// Each interval ends at a natural rest. A short ease at the ends keeps
// the tail and bill from jumping in and out of the held poses.
export function plateTime(seconds) {
  let elapsed = seconds % 39;
  let from = 0;
  for (const [to, duration, rest] of [
    [3.3, 5.6, 4.4],
    [6.8, 5.5, 3.5],
    [9.9, 5.2, 3.8],
    [13, 5, 2],
    [15, 3.2, 0.8],
  ]) {
    if (elapsed < duration) {
      const x = elapsed / duration;
      const ramp = 0.12;
      const ease =
        x < ramp
          ? (x * x) / (2 * ramp)
          : x > 1 - ramp
            ? 1 - ramp - (1 - x) ** 2 / (2 * ramp)
            : x - ramp / 2;
      return from + ((to - from) * ease) / (1 - ramp);
    }
    if (elapsed < duration + rest) return to;
    elapsed -= duration + rest;
    from = to;
  }
  return 15;
}
export async function wren(progress) {
  const scene = new T.Scene();
  scene.background = new T.Color(24, 24, 24);
  const camera = new T.OrthographicCamera(-3.43, 3.43, 2.5725, -2.5725, 0.08, 75);
  const [keel, torso] = pivot(scene, 'Keel', -0.05, 0.03, 0);
  const mantle = new T.Group();
  torso.add(mantle);
  // Approximate shares of build time, with the longest stretch split by texture tile.
  const fold = body(mantle);
  await progress?.(0.15);
  const [neck, skull] = pivot(torso, 'Neck', 1.025, 1.32, 0);
  const breathe = bindNeck(mantle, neck, fold);
  const face = head(skull);
  await progress?.(0.25);
  const fly = await flight(torso, (fraction) => progress?.(0.25 + 0.4 * fraction));
  await progress?.(0.8);
  const sway = perch(scene);
  // Low sun across the shoulder and pad. The fill keeps the far wing
  // and the two fruit distinct when the camera turns behind the bird.
  const key = new T.DirectionalLight(0xfff4e6, 4.34);
  key.position.set(7.3 * sin(-0.7), 4.42, 7.3 * cos(-0.7));
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, {
    left: -4.1,
    right: 4.1,
    top: 3.65,
    bottom: -4.2,
    near: 0.5,
    far: 20,
  });
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.normalBias = 0.004;
  key.shadow.bias = -0.000057;
  key.shadow.radius = 1.05;
  const rim = new T.DirectionalLight(0xfff2e2, 2.86);
  rim.position.set(4.6, 2.8, -3.8);
  const fill = new T.HemisphereLight(0xf5f9ff, 0xf6ece7, 1.09);
  const bounce = new T.DirectionalLight(0xf1f4ff, 0.71);
  bounce.position.set(3, 0.85, 4.3);
  // A skylight across the exposed outer webs keeps the pale bars
  // distinct in the shadow of the raised tail.
  const sky = new T.DirectionalLight(0xf1f7ff, 1.44);
  sky.position.set(-6.1, 1.52, -1.46);
  scene.add(key, rim, fill, bounce, sky);
  const focus = vec(),
    eye = vec();
  function view(yaw = 0.025, elevation = 0.03, zoom = 1, target = [0, 0, 0]) {
    focus.set(...target);
    eye.set(sin(yaw) * cos(elevation), sin(elevation), cos(yaw) * cos(elevation));
    camera.position.copy(focus).addScaledVector(eye, 16);
    camera.lookAt(focus);
    if (camera.zoom !== zoom) {
      camera.zoom = zoom;
      camera.updateProjectionMatrix();
    }
  }
  let rest = 0;
  function update(t, auto = true, season = 'study') {
    const f = (t + 1.28) % 15;
    const pulse = (a, b, c, d) => smooth((f - a) / (b - a)) * (1 - smooth((f - c) / (d - c)));
    const song = pulse(0.54, 1.04, 2.92, 3.27) + pulse(9.42, 9.92, 10.71, 11.02);
    const inspect = pulse(4.34, 4.64, 6.44, 6.85);
    const dip = pulse(11.88, 12.29, 13.06, 13.45);
    const tilt = pulse(7.41, 7.63, 8.04, 8.3);
    // Match the singing pose smoothly across the end of the loop.
    const join = smooth((t - 14.1) / 0.9);
    const oscillate = (frequency) =>
      sin(frequency * t) * (1 - join) + sin(frequency * (t - 15)) * join;
    const trillAt = (u) => 0.5 + 0.5 * cos(28.7 * u + 1.81 * sin(5.23 * u));
    const trill = trillAt(t) * (1 - join) + trillAt(t - 15) * join;
    const note = song * (0.41 + 0.59 * trill);
    const blink = [2.927, 5.333, 8.62, 12.096, 13.8].reduce(
      (b, c) => b + exp(-((f - c) ** 2) / 0.00184),
      0
    );
    const twitch = pulse(3.56, 3.75, 3.89, 4.52) + pulse(8.13, 8.27, 8.37, 8.87) + 0.64 * dip;
    // A small shake travels from the shoulder down the folded wing.
    // Sample the same envelope twice so scrubbing never depends on history.
    const shake = (delay) =>
      pulse(7.18 + delay, 7.38 + delay, 7.6 + delay, 7.84 + delay) *
        (0.6 + 0.4 * sin(39.5 * (t - delay))) +
      0.32 * twitch;
    const fluff = shake(0);
    const breath = 0.36 + 0.29 * oscillate(4.52) + 0.47 * note;
    const pitch =
      -0.32 * (1 - song) -
      0.039 * song +
      0.016 * (trill - 1) * song +
      0.115 * tilt -
      0.34 * dip +
      0.019 * oscillate(2.18);
    // The call carries just past the shoulder. Keep the bill off the
    // tail's axis even when the bird is held still and viewed end on.
    const yaw = -0.041 + 0.328 * song - 0.55 * inspect + 0.159 * tilt + 0.061 * oscillate(1.417);
    keel.rotation.z = -0.046 * (1 - song) + 0.005 * oscillate(3) - 0.06 * dip;
    keel.position.y = 0.03 + 0.008 * oscillate(4.52) - 0.028 * dip;
    neck.rotation.set(0.09 * inspect - 0.117 * tilt + 0.018 * song, yaw, pitch, 'YXZ');

    face?.(t, note, blink);
    // The lifted fan is a short display from the field illustration.
    // Between phrases the vanes fold along the tail and lower behind the feet.
    rest = pulse(2.81, 4.28, 9.37, 10.03) + pulse(10.78, 11.98, 13.98, 14.99);
    breathe(breath, pitch, yaw, rest);
    fly(t, twitch, fluff, rest, shake(0.109));
    sway(auto ? 0 : t, season);
    if (auto) view(-0.057, 0.102, 0.962, [0.018, 0.075, 0]);
  }
  update(0);
  return {
    scene,
    camera,
    toneMapping: T.NeutralToneMapping,
    exposure: 1.18,
    update,
    view,
    get tailFold() {
      return rest;
    },
  };
}
