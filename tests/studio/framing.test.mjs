import { ToneMapper } from '../../src/studio/tone.js';
import test from 'node:test';
import assert from 'node:assert/strict';
import { OrthographicCamera, Vector3 } from 'three/webgpu';
import { Stage, releaseScene } from '../../src/scenes/stage.js';
import { approach, crop, homeView, panBy, zoomAt } from '../../src/studio/framing.js';
import { plateTime } from '../../src/scenes/wren.js';
import { scenes } from '../../src/scenes/scenes.js';
import { workingSize } from '../../src/transport/image-transport.js';
import { fine } from '../../src/studio/studio-look.js';

test('a scene zoom remains anchored at the selected feature after orbiting', () => {
  const source = new OrthographicCamera(-4, 4, 3, -3, 0.05, 70);
  source.position.set(0.5, 2, 16);
  source.lookAt(0, 0, 0);
  source.updateMatrixWorld();
  const stage = new Stage({});
  stage.model = { camera: source };
  const original = source.matrixWorld.clone();
  const view = [0.57, -0.4, 1.1, 0, 0, 0];
  const subject = new Vector3(0.34, 0.42, -0.3).unproject(stage.framedCamera(view));
  zoomAt(view, 2.41, 0.34 / 2, 0.42 * 0.375, scenes[0]);
  const final = subject.project(stage.framedCamera(view));
  assert.ok(Math.abs(final.x - 0.34) < 1e-6);
  assert.ok(Math.abs(final.y - 0.42) < 1e-6);
  assert.ok(source.matrixWorld.equals(original));
  assert.equal(source.zoom, 1);
});
test('the Mandelbulb stays under the pointer throughout a deep zoom and settles exactly', () => {
  const bulb = scenes.find((entry) => entry.id === 'mandelbulb');
  const stage = new Stage({});
  stage.model = bulb.create();
  try {
    stage.model.update(0);
    let view = [0.3, -0.28, 1, 0, 0, 0];
    const point = new Vector3(0.22, 0.24, 0).unproject(stage.framedCamera(view));
    const goal = view.slice();
    for (let i = 0; i < 27; i++) {
      zoomAt(goal, 2, 0.11, 0.09, bulb);
      for (let frame = 0; frame < 6; frame++) {
        view = approach(view, goal, 0.3);
        const p = point.clone().project(stage.framedCamera(view));
        assert.ok(Math.abs(p.x - 0.22) < 1e-6);
        assert.ok(Math.abs(p.y - 0.24) < 1e-6);
      }
    }
    for (let i = 0; i < 40; i++) view = approach(view, goal, 0.3);
    assert.deepEqual(view, goal);
    assert.equal(view[2], 2 ** 26);
    assert.equal(bulb.playbackRate(view[2]) * view[2], 7);
    panBy(view, 1 / 1024, 0, true);
    const shifted = point.project(stage.framedCamera(view));
    assert.ok(Math.abs(shifted.x - (0.22 - 2 / 1024)) < 1e-6);
    assert.deepEqual(approach(view, homeView(), 1), homeView());
  } finally {
    releaseScene(stage.model);
  }
});

test('a model can be inspected more closely than a cropped image', () => {
  const model = homeView(),
    image = homeView();
  zoomAt(model, 100, 0, 0, scenes[0]);
  zoomAt(image, 100, 0, 0, null);
  assert.equal(model[2], 24);
  assert.equal(image[2], 7);
});

test('image framing crops the source, respects mirroring, clamps panning and resets', () => {
  const v = homeView();
  assert.deepEqual(crop(v, 1920, 1080), [240, 0, 1440, 1080]);
  zoomAt(v, 2, 0.25, 0.125, false);
  assert.deepEqual(crop(v, 1920, 1080), [780, 180, 720, 540]);
  assert.deepEqual(crop(v, 1920, 1080, true), [420, 180, 720, 540]);
  panBy(v, -20, 20, false);
  assert.deepEqual(crop(v, 1920, 1080), [240, 0, 720, 540]);
  zoomAt(v, 0.02, 0.2, 0.15, false);
  assert.deepEqual(crop(v, 1920, 1080), [240, 0, 1440, 1080]);
});
test('opening pose stays still, with stationary passages inside the slower loop', () => {
  assert.ok(scenes[0].paused);
  assert.equal(scenes[0].frameTime, plateTime);
  assert.equal(plateTime(0), 0);
  assert.equal(plateTime(39), 0);
  for (const t of [6, 16, 25, 34]) assert.equal(plateTime(t), plateTime(t + 0.8));
  let last = 0;
  for (let i = 1; i < 39 * 60; i++) {
    const at = plateTime(i / 60);
    assert.ok(at >= last && at - last < 0.018);
    last = at;
  }
  assert.equal(last, 15);
});
test('analysis tile size supports every combination of detail and budget', () => {
  for (const w of [512, 768, 1024, 1536]) {
    for (let n = 2000; n <= 250000; n += 1000) {
      const [a, b] = workingSize(w, 0.75 * w, n);
      assert.equal(a % 32, 0);
      assert.equal(b, 0.75 * a);
      const perTile = (64 * n) / (a * b);
      assert.ok(perTile <= 23 && perTile >= 1.59);
    }
  }
  assert.deepEqual(workingSize(1024, 768, fine.count), [1024, 768]);
});

test('the plate curve preserves paper and clears on the next scene', () => {
  const curve = new ToneMapper();
  curve.set(scenes[0].captureTone);
  assert.equal(curve.map(0), 0);
  assert.equal(curve.map(1), 1);
  assert.ok(curve.map(0.25) < 0.25 && curve.map(0.75) > 0.75);
  for (const scene of scenes.slice(1)) {
    curve.set(scene.captureTone);
    assert.ok(curve.identity);
  }
});

test('a close crop keeps the eye in frame through the song, turns and dip', async () => {
  const stage = new Stage({});
  const entry = scenes[0];
  const model = (stage.model = await entry.create());
  try {
    const eye = model.scene.getObjectByName('Near eye');
    const close = [0.212, -0.095, 3.08, 0.22, 0.241, 0.012];
    const point = new Vector3();
    for (let frame = 0; frame <= 150; frame++) {
      model.update(frame / 10);
      model.camera.updateMatrixWorld();
      const camera = stage.framedCamera(close);
      eye.getWorldPosition(point).project(camera);
      assert.ok(
        Math.abs(point.x) < 0.8 && Math.abs(point.y) < 0.8,
        'eye at ' + frame / 10 + 's: ' + point.toArray()
      );
    }
    // The three catchlights sit above the lens and below the blink.
    const highlights = eye.children.filter((c) => c.name.includes('catchlight'));
    assert.equal(highlights.length, 3);
    for (const { geometry } of highlights) {
      const pos = geometry.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        const r2 = (pos.getX(i) / 17.3) ** 2 + (pos.getY(i) / 15) ** 2;
        assert.ok(r2 < 1);
        const height = pos.getZ(i) - (12.3 - 6 * r2);
        assert.ok(height > 0 && height < 3);
      }
    }
  } finally {
    releaseScene(model);
  }
});

test('front and back keep the bill and both halves of the tail in frame during the song', async () => {
  const stage = new Stage({});
  const entry = scenes[0];
  const model = (stage.model = await entry.create());
  try {
    const parts = [];
    model.scene.traverse((part) => {
      if (part.name === 'Upper bill and nares' || part.name === 'Rectrices') parts.push(part);
    });
    assert.equal(parts.length, 3);
    const point = new Vector3();
    for (const view of [
      [1.459, 0.141, 1.307, 0, 0.093, 0.024],
      [-1.69, 0.137, 1.31, 0, 0.086, 0.032],
    ]) {
      for (let frame = 0; frame <= 150; frame++) {
        model.update(frame / 10);
        model.scene.updateMatrixWorld(true);
        const camera = stage.framedCamera(view);
        for (const part of parts) {
          // Step across rows as well as down the shaft of each vane.
          for (let i = 0; i < part.geometry.attributes.position.count; i += 17) {
            part.getVertexPosition(i, point).applyMatrix4(part.matrixWorld).project(camera);
            assert.ok(Math.max(Math.abs(point.x), Math.abs(point.y)) < 0.96, part.name);
          }
        }
      }
    }
  } finally {
    releaseScene(model);
  }
});
