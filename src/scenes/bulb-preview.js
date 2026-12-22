import { referenceZoom } from './bulb-orbit.js';

const widths = [384, 512, 640, 768, 1024, 1280, 1536];
const budget = 1000 / 60;

function preview(minimum) {
  const floor = widths.indexOf(minimum);
  let level = floor,
    limit,
    fast = 0,
    late = 0,
    cooldown = 0;
  return {
    width(detail) {
      if (detail !== limit) {
        limit = detail;
        level = floor;
        fast = late = cooldown = 0;
      }
      return Math.min(detail, widths[level]);
    },
    record(ms) {
      if (!Number.isFinite(ms) || ms <= 0 || limit <= minimum) return;
      // Require sustained headroom to add pixels. Back off quickly if the
      // new width misses frames, then let it settle before trying again.
      if (cooldown) cooldown--;
      if (ms > budget) {
        fast = 0;
        if (level > floor && ++late >= 3) {
          level = ms > 2 * budget ? floor : level - 1;
          cooldown = 48;
          late = 0;
        }
        return;
      }
      late = Math.max(0, late - 1);
      if (cooldown || widths[level] >= limit) return;
      fast = ms < 0.75 * budget ? fast + 1 : Math.max(0, fast - 1);
      if (fast >= 8 && widths[level + 1] <= limit) {
        level++;
        fast = late = 0;
      }
    },
  };
}

// The deep orbit costs much more per pixel. Keep its timings separate so
// crossing the boundary in either direction starts at a known width.
export function bulbPreview() {
  const wide = preview(640);
  const deep = preview(384);
  return (zoom) => (zoom >= referenceZoom ? deep : wide);
}
