// A reference orbit shared by all rays in a close-up. Keep the camera,
// the central ray and the iterates in double precision until upload.
export const iterations = 96;
export const radius = 1.24;
export const referenceZoom = 2048;

function trace(x, y, z, orbit) {
  let a = x,
    b = y,
    c = z,
    dr = 1;
  for (let i = 0; i <= iterations; i++) {
    const rho = Math.hypot(a, b);
    const r = Math.hypot(rho, c);
    if (orbit) {
      orbit[i].set(a, b, c, 0);
      orbit[0].w = i;
    }
    if (r > 2.5 || dr > 1e20 || i === iterations) return (0.5 * Math.log(Math.max(1, r)) * r) / dr;
    const theta = 8 * Math.atan2(rho, c);
    const phi = 8 * Math.atan2(b, a);
    const r7 = r ** 7;
    dr = dr * 8 * r7 + 1;
    const ring = r7 * r * Math.sin(theta);
    a = x + ring * Math.cos(phi);
    b = y + ring * Math.sin(phi);
    c = z + r7 * r * Math.cos(theta);
  }
}

// The last vector locates the reference in the camera plane and along
// the ray. A miss leaves a zero-length orbit for the ordinary estimator.
export function referenceOrbit(camera, height, orbit) {
  const scale = (height * camera.projectionMatrix.elements[5]) / 2;
  const m = camera.matrixWorldInverse.elements;
  const x = -m[12],
    y = -m[13];
  const view = orbit[iterations + 1];
  view.set(-x * scale, -y * scale, 0, 0);
  orbit[0].set(0, 0, 0, 0);
  if (camera.zoom < referenceZoom) return;
  const e = camera.matrixWorld.elements;
  const extent = Math.sqrt(Math.max(0, radius ** 2 - x * x - y * y));
  // Reserve the shortcut for long grazing approaches that would exhaust
  // the GPU march. Keep several frame widths of clearance on every step.
  const margin = ((camera.right - camera.left) * 4) / camera.zoom;
  let start;
  let depth = -extent;
  for (let i = 0; i < 1024 && depth < extent; i++) {
    const a = x * e[0] + y * e[4] - depth * e[8];
    const b = x * e[1] + y * e[5] - depth * e[9];
    const c = x * e[2] + y * e[6] - depth * e[10];
    const gap = trace(a, b, c);
    if (gap < margin) start ??= depth;
    if (gap < 0.42 / scale) {
      trace(a, b, c, orbit);
      view.set(0, 0, depth, i > 350 ? start - depth : 0);
      return;
    }
    depth += 0.87 * gap;
  }
}
