import * as T from 'three/webgpu';
import {
  Fn,
  Loop,
  If,
  Break,
  float,
  vec2,
  vec3,
  vec4,
  positionGeometry,
  dot,
  abs,
  max,
  min,
  clamp,
  select,
  mix,
  normalize,
  sqrt,
  log,
  smoothstep,
  cameraWorldMatrix,
  uniformArray,
  length,
  int,
  screenCoordinate,
  cameraProjectionMatrix,
  screenSize,
} from 'three/tsl';
import { referenceOrbit, radius, iterations } from './bulb-orbit.js';
import { bulbPreview } from './bulb-preview.js';

// Triple angle doubling for the polar and azimuthal angles of z⁸.
const square = (a) => vec2(a.x.mul(a.x).sub(a.y.mul(a.y)), a.x.mul(a.y).mul(2)).toVar();
const octuple = (a) => square(square(square(a)));

const orbit = uniformArray(Array.from({ length: iterations + 2 }, () => new T.Vector4()))
  .setName('bulbReference')
  .onRenderUpdate(({ camera, renderer }, self) => {
    referenceOrbit(camera, renderer.domElement.height, self.array);
  });

// For complex squaring, (a + d)² - a² = d(2a + d). Carry the difference
// through all three doublings without subtracting two nearly equal powers.
function powerDelta(a, d) {
  for (let i = 0; i < 3; i++) {
    const b = a.mul(2).add(d).toVar();
    d = vec2(d.x.mul(b.x).sub(d.y.mul(b.y)), d.x.mul(b.y).add(d.y.mul(b.x))).toVar();
    a = square(a);
  }
  return [a, d];
}

function perturb(base, d, rho) {
  const r = length(base.xy).toVar();
  const dr = dot(d.xy, base.xy.mul(2).add(d.xy)).div(r.add(rho)).toVar();
  const axis = base.xy.div(max(r, 1e-18)).toVar();
  const [theta, dt] = powerDelta(vec2(base.z, r), vec2(d.z, dr));
  const [phi, dp] = powerDelta(axis, d.xy.sub(axis.mul(dr)).div(rho));
  return vec3(phi.mul(dt.y).add(dp.mul(theta.y.add(dt.y))), dt.x);
}

// Power-eight Mandelbulb. Keep this as a single shared shader function for
// the eye ray, the surface normal, the skylight and the cast shadow.
const distance = Fn(
  ({ p }) => {
    const point = orbit.element(0).xyz.add(p).toVar();
    const z = point.toVar();
    const delta = p.toVar();
    const limit = int(orbit.element(0).w).toVar();
    const r2 = dot(z, z).toVar();
    const dr = float(1).toVar();
    Loop(iterations, ({ i }) => {
      If(r2.greaterThan(6.25).or(dr.greaterThan(1e20)), () => Break());
      const rho = sqrt(max(dot(z.xy, z.xy), 1e-18)).toVar();
      const r = sqrt(max(r2, 1e-18)).toVar();
      const r7 = r2.mul(r2).mul(r2).mul(r).toVar();
      dr.assign(dr.mul(8).mul(r7).add(1));
      // Switch to the direct power once the two orbits are well separated.
      If(i.lessThan(limit).and(dot(delta, delta).lessThan(0.0001)), () => {
        const base = orbit.element(i).xyz.toVar();
        delta.assign(perturb(base, delta, rho).add(p));
        z.assign(orbit.element(i.add(1)).xyz.add(delta));
      }).Else(() => {
        limit.assign(0);
        const theta = octuple(vec2(z.z, rho));
        const azimuth = select(rho.greaterThan(1e-9), z.xy.div(rho), vec2(1, 0));
        const phi = normalize(octuple(azimuth));
        z.assign(vec3(phi.mul(theta.y), theta.x).add(point));
      });
      r2.assign(dot(z, z));
    });
    return log(max(r2, 1)).mul(sqrt(r2)).mul(0.25).div(dr);
  },
  { p: 'vec3', return: 'float' }
);

const halfHeight = 1.335;
const etching = Fn(() => {
  const center = orbit.element(iterations + 1);
  const anchor = orbit.element(0).xyz;
  const ray = cameraWorldMatrix[2].xyz.negate().toVar();
  const pixel = float(2).div(cameraProjectionMatrix[1].y.mul(screenSize.y));
  const xy = screenCoordinate
    .sub(screenSize.mul(0.5))
    .mul(vec2(1, -1))
    .sub(center.xy)
    .mul(pixel)
    .toVar();
  const plane = cameraWorldMatrix[0].xyz.mul(xy.x).add(cameraWorldMatrix[1].xyz.mul(xy.y)).toVar();
  const origin = plane.add(anchor).sub(ray.mul(center.z)).toVar();
  const extent = sqrt(max(float(radius * radius).sub(dot(origin, origin)), 0)).toVar();
  extent.lessThanEqual(0).discard();
  const anchored = orbit.element(0).w.greaterThan(0);
  const depth = select(center.w.lessThan(0), center.w, extent.negate().sub(center.z)).toVar();
  const nearest = depth.toVar();
  const smallest = float(10).toVar();
  // A fraction of a pixel, with a floor for 32-bit distance estimates.
  const footprint = max(pixel.mul(0.42), select(anchored, 1e-12, 2.2e-7)).toVar();
  // At a silhouette a neighboring ray can hit a different depth layer.
  // Its offset needs a correspondingly larger rounding allowance.
  const tolerance = (t) =>
    max(footprint, select(abs(t).greaterThan(0.01), 2.2e-7, abs(t).mul(1.2e-7)));
  Loop(512, () => {
    const gap = distance({ p: plane.add(ray.mul(depth)) }).toVar();
    // If a grazing ray runs out of steps, use its closest approach.
    If(gap.lessThan(smallest), () => {
      smallest.assign(gap);
      nearest.assign(depth);
    });
    If(gap.lessThan(tolerance(depth)), () => Break());
    depth.addAssign(gap.mul(0.87));
    If(depth.add(center.z).greaterThan(extent), () => Break());
  });
  depth.add(center.z).greaterThan(extent).discard();
  const p = plane.add(ray.mul(nearest)).toVar();
  const epsilon = tolerance(nearest).toVar();
  // Inverse zoom. Ease from shading whole lobes to shading individual folds.
  const scale = float(1 / halfHeight)
    .div(cameraProjectionMatrix[1].y)
    .toVar();
  const detail = smoothstep(0, 1, float(1).sub(sqrt(sqrt(scale)))).toVar();

  // A tetrahedral stencil keeps the small terraces out of the noise floor.
  const step = epsilon.mul(mix(1, 1.6, detail)).toVar();
  const gradient = vec3(0).toVar();
  for (const [x, y, z] of [
    [1, -1, -1],
    [-1, -1, 1],
    [-1, 1, -1],
    [1, 1, 1],
  ]) {
    const axis = vec3(x, y, z);
    gradient.addAssign(axis.mul(distance({ p: p.add(axis.mul(step)) })));
  }
  const n = normalize(gradient.sub(ray.mul(epsilon.mul(0.00001)))).toVar();
  const sky = float(0).toVar();
  // Let nearby folds catch reflected light even in the shadow of a large lobe.
  const local = min(1, scale.mul(7)).toVar();
  for (const size of [local.mul(0.006), local.mul(0.028), local.mul(0.13), sqrt(local).mul(0.48)]) {
    const h = epsilon.mul(2).add(size);
    sky.addAssign(
      clamp(
        distance({ p: p.add(n.mul(h)) })
          .div(h)
          .mul(1.65),
        0,
        1
      )
    );
  }
  sky.mulAssign(0.25);

  // Raking light stays above and to the left. Fade out distant blockers
  // as the view narrows so a single lobe cannot shade the entire print.
  const lamp = normalize(cameraWorldMatrix[1].xyz.sub(cameraWorldMatrix[0].xyz).sub(ray.mul(0.68)));
  const diffuse = max(dot(n, lamp), 0).toVar();
  const reach = scale.mul(1.6).toVar();
  const visibility = float(1).toVar();
  const from = p.add(n.mul(epsilon.mul(2.0))).toVar();
  const travel = epsilon.mul(3.2).toVar();
  If(diffuse.greaterThan(0), () => {
    Loop(40, () => {
      If(travel.greaterThan(reach), () => Break());
      const d = distance({ p: from.add(lamp.mul(travel)) }).toVar();
      const penumbra = d.mul(5).div(travel);
      const fade = smoothstep(reach.mul(0.55), reach, travel);
      visibility.assign(min(visibility, mix(penumbra, 1, fade)));
      If(visibility.lessThan(0.04), () => Break());
      travel.addAssign(max(d, epsilon.mul(2)));
    });
  });

  // The rim and broad bounce stay fixed in world space during an orbit.
  const sun = normalize(vec3(-0.63, 0.83, 0.49));
  const key = diffuse.mul(visibility);
  const rim = max(dot(n, normalize(vec3(0.8, 0.35, -0.45))), 0);
  const bounce = smoothstep(-0.86, 0.95, dot(normalize(p.add(anchor)), sun));
  const wide = sky
    .mul(sky)
    .mul(bounce.mul(0.54).add(0.44))
    .add(key.mul(0.9))
    .add(rim.mul(sky).mul(0.36));
  const close = sky
    .mul(sky)
    .mul(0.54)
    .add(diffuse.mul(0.23))
    .add(key.mul(0.72))
    .add(rim.mul(0.12))
    .add(0.055);
  const lit = mix(wide, close, detail);

  // A fixed shoulder preserves detail without metering each crop.
  const highlight = max(lit.sub(0.7), 0);
  const tone = lit.sub(highlight).add(highlight.div(highlight.mul(2.25).add(1)));
  const pigment = smoothstep(mix(0.04, 0.08, detail), 1.08, tone)
    .mul(0.98)
    .add(0.002);
  return pigment.mul(vec3(1.06, 1.01, 0.92));
});

export function mandelbulb() {
  const scene = new T.Scene();
  scene.background = new T.Color(0xffffff);
  const camera = new T.OrthographicCamera(-1.78, 1.78, halfHeight, -halfHeight, 0.05, 12);
  const material = new T.MeshBasicNodeMaterial();
  // Trace the sphere analytically. At deep zoom a projected mesh can
  // span billions of pixels and lose triangles to clipping precision.
  material.vertexNode = vec4(positionGeometry.xy, 0, 1);
  material.colorNode = etching();
  const shell = new T.Mesh(new T.PlaneGeometry(2, 2), material);
  shell.frustumCulled = false;
  shell.name = 'Mandelbulb';
  scene.add(shell);
  function update(t) {
    const a = 0.32 + (t * Math.PI) / 48;
    const b = 0.17 + 0.34 * Math.sin((t * Math.PI) / 48);
    camera.position.set(
      5 * Math.sin(a) * Math.cos(b),
      5 * Math.sin(b),
      5 * Math.cos(a) * Math.cos(b)
    );
    camera.lookAt(0, 0, 0);
  }
  function setPolarity(light) {
    scene.background.setHex(light ? 0x000000 : 0xffffff);
  }
  return { scene, camera, update, setPolarity, preview: bulbPreview() };
}
