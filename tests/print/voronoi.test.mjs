import test from 'node:test';
import assert from 'node:assert/strict';
import { voronoiSegments } from '../../src/print/voronoi.js';
import { svgPrint } from '../../src/print/print-export.js';
import { random } from '../../src/geometry/engine.js';

function checkDiagram(points, width = 400, height = 300) {
  const dots = Float32Array.from(points.flatMap(([x, y]) => [x, y, 0.001]));
  const original = dots.slice(),
    mesh = voronoiSegments(dots, width, height);
  assert.deepEqual(dots, original, 'Display triangulation must not mutate solver output');
  assert.equal(mesh.length % 4, 0);
  assert.ok(mesh.every((x) => Number.isFinite(x) && x >= 0 && x <= 1));
  let interior = 0;
  for (let i = 0; i < mesh.length; i += 4) {
    const [x0, y0, x1, y1] = mesh.subarray(i, i + 4);
    if ((x0 === x1 && (x0 === 0 || x0 === 1)) || (y0 === y1 && (y0 === 0 || y0 === 1))) continue;
    // Check three places on every interior edge against an independent brute
    // force nearest-site oracle, including the non-square image metric.
    for (const t of [0.1, 0.5, 0.9]) {
      const x = x0 * (1 - t) + x1 * t,
        y = y0 * (1 - t) + y1 * t,
        distances = [];
      for (let j = 0; j < dots.length; j += 3)
        distances.push(((x - dots[j]) * width) ** 2 + ((y - dots[j + 1]) * height) ** 2);
      distances.sort((a, b) => a - b);
      assert.ok(
        Math.abs(distances[0] - distances[1]) < 0.03,
        'Each edge must separate the two nearest sites'
      );
    }
    interior++;
  }
  return { mesh, interior };
}

test('Voronoi handles empty, singleton, two-site, collinear, and duplicate frames', () => {
  assert.equal(checkDiagram([]).mesh.length, 0);
  assert.equal(checkDiagram([[0.5, 0.5]]).mesh.length, 16);
  assert.ok(
    checkDiagram([
      [0.25, 0.25],
      [0.75, 0.75],
    ]).interior > 0
  );
  assert.ok(
    checkDiagram([
      [0.2, 0.5],
      [0.4, 0.5],
      [0.6, 0.5],
      [0.8, 0.5],
    ]).interior > 0
  );
  checkDiagram([
    [0.25, 0.25],
    [0.25, 0.25],
    [0.75, 0.75],
  ]);
});

test('Voronoi edges satisfy the nearest-site metric on rectangular source images', () => {
  const rng = random(54);
  const points = Array.from({ length: 150 }, () => [rng(), rng()]);
  assert.ok(checkDiagram(points).interior > 150);
  assert.ok(checkDiagram(points, 800, 200).interior > 150);
});

test('SVG exports equal-radius vector circles with optional clipped mesh and paper', () => {
  const dots = new Float32Array([0.25, 0.5, 0.01, 0.75, 0.5, 0.01]);
  const plain = svgPrint(dots, 0.01);
  assert.equal((plain.match(/<circle /g) || []).length, 2);
  assert.equal((plain.match(/r="16"/g) || []).length, 2);
  assert.ok(plain.includes('cx="400" cy="600"'));
  assert.ok(plain.includes('fill="#faf9f3"'));
  assert.ok(!plain.includes('<path'));
  const overlay = svgPrint(dots, 0.01, voronoiSegments(dots, 400, 300), 800);
  assert.ok(overlay.includes('stroke-width="1.1"'));
  assert.ok(overlay.indexOf('<path') < overlay.indexOf('<circle'));
  assert.equal((svgPrint(new Float32Array(), 0.01).match(/<circle /g) || []).length, 0);
});
