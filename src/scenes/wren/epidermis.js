// A single procedural albedo atlas shared by pads, tunas and petals.
// The lower half holds a dusty epidermis. The top half contains a fruit
// circumference on the left and a fan of veins on the right.
import * as T from 'three/webgpu';
const { min, max, sin, cos, floor, pow, abs, PI } = Math;
const mix = (a, b, u) => a + (b - a) * u;
const ease = (x) => x * x * (3 - 2 * x);
const clamp = (x) => max(0, min(1, x));
export function epidermis() {
  const N = 1024;
  const pixels = new Uint8Array(N * N * 4);
  let state = 717451;
  const rand = () => (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 4294967296;
  const lattice = Float32Array.from({ length: 256 * 256 }, () => rand() * 2 - 1);
  const cell = (x, y) => lattice[(x & 255) + 256 * (y & 255)];
  function noise(x, y) {
    const i = floor(x),
      j = floor(y),
      a = ease(x - i),
      b = ease(y - j);
    return mix(mix(cell(i, j), cell(i + 1, j), a), mix(cell(i, j + 1), cell(i + 1, j + 1), a), b);
  }
  for (let j = 0; j < N; j++)
    for (let i = 0; i < N; i++) {
      const idx = (j * N + i) * 4;
      const pore = rand();
      const cloud = noise(i / 61, j / 39);
      const grain = noise(i / 4.7, j / 3.7);
      let value = 0,
        tone = 0;
      if (j < 512) {
        const patch = noise(i / 18 + 1.26 * cloud, j / 12 + cloud);
        const etch = noise(i / 2 + 3 * cloud, j / 3.2);
        const wax = 0.45 * patch + 0.56 * cloud + 0.23 * grain;
        const crease = clamp(1 - abs(wax + 0.049 * etch) * 38) * clamp(patch * 2.9);
        value =
          0.845 + 0.079 * cloud + 0.066 * patch + 0.048 * grain + 0.045 * etch - 0.18 * crease;
        value += 0.093 * (pore - 0.55) - (pore < 0.011 ? 0.19 : 0);
        tone = 0.06 * wax;
      } else if (i < 512) {
        const thread = noise(i * 0.33 + 0.9 * cloud, j / 27);
        const scar = pow(max(0, noise(i / 19, j / 18)), 3);
        const sheen = clamp(1.2 - abs(i - 263 + cloud * 39) / 96);
        value =
          0.84 +
          0.083 * grain +
          0.053 * thread +
          0.091 * cloud -
          0.21 * scar +
          0.16 * (pore - 0.49);
        tone = 0.035 * sheen + 0.05 * grain;
      } else {
        const x = (i - 768) / 246,
          t = (j - 522) / 492;
        // Subdivide the radiating folds into successively finer strands.
        const p = x + 0.023 * sin(9 * t + 5 * x) + 0.006 * cloud + 0.028 * sin(7 * x) * t;
        const fork = p - 0.04 * max(0, t - 0.27) * sin(26 * p);
        const veins = pow(0.5 + 0.5 * cos(2 * PI * 9.6 * p), 9);
        const twigs = pow(0.5 + 0.5 * cos(2 * PI * 31 * fork + 0.23 * grain), 5);
        const arc = pow(0.5 + 0.5 * sin(50 * t + 18 * x * x + cloud), 4) * clamp(6 * t - 4.3);
        value =
          0.936 +
          0.054 * cloud +
          0.026 * grain -
          0.121 * veins -
          0.069 * twigs -
          0.065 * arc +
          0.055 * (pore - 0.5);
        tone = (veins * 0.065 + twigs * 0.041) * (1 - 0.56 * t);
      }
      pixels[idx] = 255 * clamp(value + tone);
      pixels[idx + 1] = 255 * clamp(value);
      pixels[idx + 2] = 255 * clamp(value - tone);
      pixels[idx + 3] = 255;
    }
  const map = new T.DataTexture(pixels, N, N);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 4;
  map.generateMipmaps = true;
  map.magFilter = T.LinearFilter;
  map.minFilter = T.LinearMipmapLinearFilter;
  map.needsUpdate = true;
  return map;
}
