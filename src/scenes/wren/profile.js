// Cross sections along the pygostyle, keel, breast and raised neck.
// [axial position, lower contour, upper contour, half breadth]
export const rows = [
  [-1.39, 0.69, 0.71, 0.015],
  [-1.24, 0.47, 0.89, 0.18],
  [-1.02, 0.18, 1.03, 0.3],
  [-0.8, 0.005, 1.116, 0.415],
  [-0.55, -0.175, 1.16, 0.534],
  [-0.26, -0.251, 1.237, 0.584],
  [0.04, -0.23, 1.303, 0.611],
  [0.32, -0.197, 1.355, 0.601],
  [0.57, -0.092, 1.406, 0.55],
  [0.78, 0.049, 1.51, 0.479],
  [0.97, 0.238, 1.632, 0.417],
  [1.145, 0.488, 1.704, 0.353],
  [1.29, 0.886, 1.753, 0.271],
  [1.44, 1.32, 1.7, 0.085],
  [1.46, 1.55, 1.55, 0.001],
];

const extent = rows.length - 1;
// Nonuniform cubic Hermite interpolant. Retaining exact x positions lets
// the flights, scapulars and small contour feathers use the same landmarks.
export function section(x) {
  x = Math.max(rows[0][0], Math.min(rows[extent][0], x));
  let i = 1;
  while (i < extent && rows[i][0] < x) i++;
  const a = rows[Math.max(i - 2, 0)],
    b = rows[i - 1],
    d = rows[i],
    e = rows[Math.min(i + 1, extent)];
  const span = d[0] - b[0],
    t = (x - b[0]) / span;
  const at = (k) =>
    b[k] +
    (d[k] - b[k]) * (t * t * (3 - 2 * t)) +
    span *
      t *
      (1 - t) *
      (((d[k] - a[k]) / (d[0] - a[0])) * (1 - t) - ((e[k] - b[k]) / (e[0] - b[0])) * t);
  return [at(1), at(2), at(3)];
}
