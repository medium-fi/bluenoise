import { wren, plateTime } from './wren.js';
import { tower } from './tower.js';
import { mandelbulb } from './mandelbulb.js';
import { radiolaria } from './radiolaria.js';

export { Stage } from './stage.js';

// Factories construct only the selected model. Times are in seconds.
export const scenes = [
  {
    id: 'sonora',
    name: 'Cactus wren',
    create: wren,
    paused: true,
    frameTime: plateTime,
    // Develop the scene before the user's tone controls. A fixed curve
    // preserves paper white and the same exposure throughout an orbit.
    captureTone: { contrast: 56, shadows: -6, highlights: 4 },
  },
  { id: 'tower', name: 'The tower', create: tower, paused: true },
  {
    id: 'mandelbulb',
    name: 'Mandelbulb',
    create: mandelbulb,
    paused: true,
    maxZoom: 2 ** 26,
    playbackRate: (zoom) => Math.min(1, 7 / zoom),
  },
  // Keep the original scene ID for bookmarked links.
  { id: 'urchin', name: 'Radiolaria', create: radiolaria, paused: true },
];
