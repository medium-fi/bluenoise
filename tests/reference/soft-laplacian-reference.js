// Float64 reference solve of the same SPD ridge-Laplacian; no gauge projection.
export function softNewtonDirection(
  edges,
  residual,
  ridge,
  { maxIterations = 512, tolerance = 1e-6 } = {}
) {
  const n = residual.length;
  const diagonal = new Float64Array(n).fill(ridge);
  for (const [i, j, c] of edges) {
    diagonal[i] += c;
    diagonal[j] += c;
  }
  const x = new Float64Array(n),
    r = Float64Array.from(residual),
    z = r.map((v, i) => v / diagonal[i]),
    p = z.slice(),
    ap = new Float64Array(n);
  let rz = r.reduce((v, a, i) => v + a * z[i], 0),
    initial = rz;
  for (let k = 0; k < maxIterations && rz > initial * tolerance * tolerance; k++) {
    for (let i = 0; i < n; i++) ap[i] = ridge * p[i];
    for (const [i, j, c] of edges) {
      const a = c * (p[i] - p[j]);
      ap[i] += a;
      ap[j] -= a;
    }
    const denom = p.reduce((v, a, i) => v + a * ap[i], 0);
    if (!(denom > 0)) break;
    const alpha = rz / denom;
    for (let i = 0; i < n; i++) {
      x[i] += alpha * p[i];
      r[i] -= alpha * ap[i];
      z[i] = r[i] / diagonal[i];
    }
    const next = r.reduce((v, a, i) => v + a * z[i], 0),
      beta = next / rz;
    rz = next;
    for (let i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
  }
  return x;
}
