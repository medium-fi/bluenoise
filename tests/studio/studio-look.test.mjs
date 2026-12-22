import test from 'node:test';
import assert from 'node:assert/strict';
import { ToneMapper } from '../../src/studio/tone.js';
import {
  cameraPaper,
  presetsFor,
  sourceLooks,
  fine,
  studioPresets,
  paper,
  sameLook,
  normalizeLook,
  readSavedPresets,
} from '../../src/studio/studio-look.js';

test('XY only changes sampling, polarity and orientation color', () => {
  const [standard, xy] = studioPresets;
  assert.deepEqual(standard.look, paper);
  assert.deepEqual(xy.look, { ...paper, hot: true, lightMode: true, showOrientation: true });
  for (const preset of studioPresets) assert.ok(sameLook(preset.look, normalizeLook(preset.look)));
});

test('preset loading repairs stale controls and excludes session and media state', () => {
  const input = {
    count: 999999,
    ink: 77,
    exposure: 1.23,
    detailSize: 999,
    mixingFriction: 0.01,
    hot: true,
    lightMode: 'true',
    mirror: false,
    paused: true,
  };
  assert.deepEqual(normalizeLook(input), {
    ...paper,
    count: 250000,
    ink: 75,
    exposure: 1.2,
    mixingFriction: 0.01,
    hot: true,
  });
  const saved = { id: 'local', name: '  Etching  ', look: input };
  const entries = [null, { ...saved, id: 'prism' }, { ...saved, name: '' }, saved, saved];
  assert.deepEqual(readSavedPresets(JSON.stringify({ version: 1, presets: entries })), [
    { ...saved, name: 'Etching', look: normalizeLook(input) },
  ]);
  for (const raw of ['{}', null, '{', '{"version":2,"presets":[]}'])
    assert.deepEqual(readSavedPresets(raw), []);
});

test('camera Paper lifts midtones and retains distinct values across the full gray ramp', () => {
  assert.deepEqual(cameraPaper, { ...paper, contrast: 72, shadows: 40 });
  assert.deepEqual(normalizeLook(cameraPaper), cameraPaper);
  const tone = new ToneMapper();
  tone.set(cameraPaper);
  const ramp = tone.apply(Float32Array.from({ length: 256 }, (_, i) => i / 255));
  assert.equal(ramp[0], 0);
  assert.equal(ramp[255], 1);
  assert.ok(ramp[32] < 32 / 255 && ramp[128] > 0.56);
  assert.ok(ramp.every((v, i) => !i || v > ramp[i - 1]));
});

test('Paper reselects the camera curve only on camera and leaves other presets alone', () => {
  const defaults = presetsFor('camera');
  assert.equal(defaults.find((p) => p.id === 'paper').look, cameraPaper);
  assert.deepEqual(defaults.slice(1), studioPresets.slice(1));
  for (const source of ['image', 'file', 'demo']) {
    assert.equal(presetsFor(source), studioPresets);
    assert.equal(presetsFor(source)[0].look, paper);
  }
});

test('camera remembers its own tone and sizing across a return to artwork', () => {
  const select = sourceLooks();
  const entered = select(fine, 'demo', 'camera');
  assert.deepEqual(entered, cameraPaper);
  assert.deepEqual([entered.count, entered.detailSize, entered.markSize], [100000, 768, 100]);
  const adjusted = {
    ...entered,
    markSize: 115,
    detailSize: 512,
    count: 88000,
    contrast: 15,
    exposure: 0.2,
    colorSeparation: 45,
    highlights: -12,
    shadows: 23,
    blacks: -5,
    whites: 9,
  };
  const back = select(adjusted, 'camera', 'demo');
  assert.deepEqual(back, fine);
  assert.deepEqual(select(back, 'demo', 'camera'), adjusted);
  assert.equal(select(back, 'image', 'file'), back);
  assert.deepEqual(sourceLooks()(fine, 'demo', 'camera'), cameraPaper);
});

test('camera keeps edits separate from files and shares ink, polarity and sampling', () => {
  const select = sourceLooks();
  const custom = {
    ...fine,
    markSize: 135,
    detailSize: 1536,
    count: 72000,
    ink: 105,
    hot: true,
    contrast: 18,
    shadows: -30,
    colorSeparation: 70,
    whites: 20,
  };
  const camera = select(custom, 'image', 'camera');
  assert.deepEqual(camera, { ...cameraPaper, ink: 105, hot: true });
  const reset = { ...paper, lightMode: true };
  const file = select(reset, 'camera', 'file');
  assert.deepEqual(file, { ...custom, lightMode: true, ink: 100, hot: false });
  assert.deepEqual(select(file, 'file', 'camera'), reset);
});

test('Hot starts with Settle and preserves existing manual momentum choices', () => {
  assert.equal(fine.hot, false);
  assert.equal(fine.mixingAmount, 40);
  assert.equal(fine.mixingFriction, 0);
  for (const mixingFriction of [0, 0.3, 0.12, 0.03, 0.01]) {
    assert.equal(normalizeLook({ mixingFriction }).mixingFriction, mixingFriction);
  }
});
