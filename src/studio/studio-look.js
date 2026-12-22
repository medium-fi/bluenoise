// Only the print travels with a preset. Media, playback and camera preferences
// belong to the session. Numeric controls use the same units as their labels.
import { TONE_KEYS, TONE_DEFAULTS } from './tone.js';

export const paper = Object.freeze({
  hot: false,
  lightMode: false,
  showOrientation: false,
  showVoronoi: false,
  count: 100000,
  markSize: 100,
  ink: 100,
  detailSize: 768,
  colorSeparation: 0,
  ...TONE_DEFAULTS,
  mixingAmount: 40,
  mixingFriction: 0,
  smoothMixing: true,
  rounds: 2,
  blueNoise: true,
});
export const fine = Object.freeze({ ...paper, count: 192000, detailSize: 1024, markSize: 165 });

// Increase contrast around the face and lift the midtones. Leave the
// endpoints and exposure alone so windows and dark hair keep their detail.
export const cameraPaper = Object.freeze({ ...paper, contrast: 72, shadows: 40 });

// Tone and sizing belong to each source group for the session. Ink,
// polarity and the sampling controls travel with the current print.
const sourceKeys = ['count', 'detailSize', 'markSize', 'colorSeparation', ...TONE_KEYS];
export function sourceLooks() {
  let camera = cameraPaper,
    artwork = fine;
  return (look, from, to) => {
    if ((from === 'camera') === (to === 'camera')) return look;
    if (to === 'camera') artwork = look;
    else camera = look;
    const saved = to === 'camera' ? camera : artwork;
    const next = { ...look };
    for (const key of sourceKeys) next[key] = saved[key];
    return next;
  };
}

export const studioPresets = [
  { id: 'paper', name: 'Paper', look: paper },
  {
    id: 'prism',
    name: 'XY',
    look: { ...paper, hot: true, lightMode: true, showOrientation: true },
  },
  { id: 'fine', name: 'Fine', look: fine },
];
const cameraPresets = studioPresets.map((preset) =>
  preset.id === 'paper' ? { ...preset, look: cameraPaper } : preset
);
export const presetsFor = (source) => (source === 'camera' ? cameraPresets : studioPresets);
export const lookKeys = Object.keys(paper);
export const sameLook = (a, b) => lookKeys.every((key) => a[key] === b[key]);

const ranges = {
  count: [2000, 250000, 1000],
  markSize: [75, 170, 5],
  ink: [50, 140, 5],
  rounds: [1, 4, 1],
  mixingAmount: [0, 100, 1],
  colorSeparation: [0, 100, 5],
  ...Object.fromEntries(
    TONE_KEYS.map((key) => [key, key === 'exposure' ? [-3, 3, 0.1] : [-100, 100, 1]])
  ),
};
const choices = { detailSize: [512, 768, 1024, 1536], mixingFriction: [0, 0.3, 0.12, 0.03, 0.01] };

export function normalizeLook(input) {
  const result = { ...paper };
  for (const key of lookKeys) {
    const value = input?.[key];
    if (typeof value !== typeof paper[key]) continue;
    if (typeof value === 'boolean') result[key] = value;
    else if (choices[key]) {
      if (choices[key].includes(value)) result[key] = value;
    } else if (Number.isFinite(value)) {
      const [min, max, step] = ranges[key];
      result[key] = +Math.min(max, Math.max(min, Math.round(value / step) * step)).toFixed(1);
    }
  }
  return result;
}

export function readSavedPresets(json) {
  let data;
  try {
    data = JSON.parse(json);
  } catch {
    return [];
  }
  if (data?.version !== 1 || !Array.isArray(data.presets)) return [];
  const seen = new Set(studioPresets.map((p) => p.id));
  return data.presets.flatMap((p) => {
    if (
      !p ||
      typeof p.id !== 'string' ||
      !p.id ||
      seen.has(p.id) ||
      typeof p.name !== 'string' ||
      !p.name.trim() ||
      !p.look ||
      typeof p.look !== 'object' ||
      Array.isArray(p.look)
    )
      return [];
    seen.add(p.id);
    return [{ id: p.id, name: p.name.trim().slice(0, 64), look: normalizeLook(p.look) }];
  });
}
