import test from 'node:test';
import assert from 'node:assert/strict';
// Independent polynomial coefficients for a segment inside one density pixel.
// The odd terms integrate to zero; compare the closed antiderivative to the
// midpoint + curvature evaluation used by the shader.
test('midpoint curvature integrates all four cubic boundary moments exactly', () => {
  let seed = 73;
  const random = () => (seed = (1664525 * seed + 1013904223) >>> 0) / 2 ** 32;
  for (let k = 0; k < 10000; k++) {
    const rho = random(),
      x = 10 * (random() - 0.5),
      y = 10 * (random() - 0.5),
      dx = k % 13 === 0 ? 0 : 4 * (random() - 0.5),
      dy = k % 17 === 0 ? 0 : 4 * (random() - 0.5),
      h = random() / 2;
    const m = 10 * (random() - 0.5),
      first = 10 * (random() - 0.5),
      second = 10 * (random() - 0.5);
    const exact = [
      2 * h * m,
      2 * h * first + (rho * dx * dx * h ** 3) / 3,
      2 * h * y * m + (2 * rho * dx * dy * h ** 3) / 3,
      2 * h * (second + y * y * m) +
        ((2 * h ** 3) / 3) * (rho * x * dx * dx + m * dy * dy + 2 * rho * y * dx * dy),
    ];
    const value = [m, first, y * m, second + y * y * m],
      curvature = [
        0,
        rho * dx * dx,
        2 * rho * dx * dy,
        2 * rho * x * dx * dx + 2 * dy * dy * m + 4 * rho * y * dx * dy,
      ];
    for (let j = 0; j < 4; j++)
      assert.ok(
        Math.abs(2 * h * (value[j] + (h * h * curvature[j]) / 6) - exact[j]) <
          1e-12 * Math.max(1, Math.abs(exact[j]))
      );
  }
});
