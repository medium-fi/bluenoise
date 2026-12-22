import { Delaunay } from 'd3-delaunay';

// Display-only, ordinary Voronoi cells, not the solver's weighted power cells.
// Work in source pixels: normalized x/y would distort Euclidean distances on
// the 4:3 surface. D3 renders every interior edge once, clipped to the image.
export function dotTriangulation(dots, width, height) {
  const points = new Float64Array((dots.length / 3) * 2);
  for (let i = 0, j = 0; i < dots.length; i += 3, j += 2) {
    points[j] = dots[i] * width;
    points[j + 1] = dots[i + 1] * height;
  }
  return new Delaunay(points);
}

export function voronoiSegments(dots, width, height, triangulation) {
  if (!dots.length) return new Float32Array();
  const diagram = (triangulation ?? dotTriangulation(dots, width, height)).voronoi([
    0,
    0,
    width,
    height,
  ]);
  let segments = new Float32Array(Math.max(16, dots.length * 4 + 16)),
    length = 0,
    x = 0,
    y = 0;
  const path = {
    moveTo(nextX, nextY) {
      x = nextX;
      y = nextY;
    },
    lineTo(nextX, nextY) {
      if (x !== nextX || y !== nextY) {
        if (length + 4 > segments.length) {
          const larger = new Float32Array(segments.length * 2);
          larger.set(segments);
          segments = larger;
        }
        segments[length++] = x / width;
        segments[length++] = y / height;
        segments[length++] = nextX / width;
        segments[length++] = nextY / height;
      }
      x = nextX;
      y = nextY;
    },
    rect(x, y, w, h) {
      this.moveTo(x, y);
      this.lineTo(x + w, y);
      this.lineTo(x + w, y + h);
      this.lineTo(x, y + h);
      this.lineTo(x, y);
    },
  };
  diagram.render(path);
  diagram.renderBounds(path);
  return segments.slice(0, length);
}
