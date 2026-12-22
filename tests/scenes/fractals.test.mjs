import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Box3, Vector3, Vector4 } from 'three/webgpu';
import { iterations, radius, referenceOrbit } from '../../src/scenes/bulb-orbit.js';
import { bulbPreview } from '../../src/scenes/bulb-preview.js';
import { homeView } from '../../src/studio/framing.js';
import { ToneMapper } from '../../src/studio/tone.js';
import { Stage, scenes } from '../../src/scenes/scenes.js';
import { releaseScene } from '../../src/scenes/stage.js';

for (const [id, period] of [
  ['mandelbulb', 96],
  ['tower', 90],
]) {
  test(id + ' opens still, supports free framing and returns to its opening pose', () => {
    const entry = scenes.find((e) => e.id === id);
    assert.equal(entry.paused, true);
    const stage = new Stage({});
    const model = entry.create();
    stage.model = model;
    const { scene, camera } = model;
    const pose = (t) => {
      model.update(t);
      camera.updateMatrixWorld(true);
      scene.updateMatrixWorld(true);
      const values = camera.matrixWorld.toArray();
      scene.traverse((o) => values.push(...o.matrixWorld.elements));
      return values;
    };
    try {
      const rest = pose(0);
      assert.notDeepEqual(pose(period / 4), rest);
      assert.ok(pose(period).every((v, i) => Math.abs(v - rest[i]) < 1e-6));
      for (const view of [homeView(), [0.26, -0.37, 2.7, 0.21, 0.03, 0]]) {
        const framed = stage.framedCamera(view);
        assert.ok(framed.projectionMatrix.elements.every(Number.isFinite));
        assert.ok(framed.matrixWorldInverse.elements.every(Number.isFinite));
      }
      if (id === 'tower') {
        const traveler = scene.getObjectByName('Traveller');
        const close = [-0.33, 0.07, 5.79, 0.146, -0.095, 0.314];
        const midpoint = new Box3().setFromObject(traveler).getCenter(new Vector3());
        midpoint.project(stage.framedCamera(close));
        assert.ok(Math.abs(midpoint.x) < 0.45 && Math.abs(midpoint.y) < 0.6);
      } else {
        // The opening view must clear the whole bounding sphere.
        assert.ok(radius < camera.top);
      }
    } finally {
      releaseScene(model);
    }
  });
}

test('Mandelbulb motion learns separate widths on either side of the deep orbit', () => {
  const preview = bulbPreview();
  const wide = preview(1);
  assert.equal(wide.width(1024), 640);
  for (let i = 0; i < 20; i++) wide.record(9);
  assert.equal(preview(2047).width(1024), 1024);
  const deep = preview(2048);
  assert.equal(deep.width(1024), 384);
  for (let i = 0; i < 20; i++) deep.record(8);
  assert.equal(preview(2 ** 26).width(1024), 640);
  for (let i = 0; i < 4; i++) deep.record(45);
  assert.equal(deep.width(1024), 384);
  assert.equal(wide.width(1024), 1024);
});

test('the motion preview respects Detail and avoids repeated changes near the frame budget', () => {
  const view = bulbPreview()(1);
  for (const detail of [1536, 512, 768, 256, 1024]) {
    for (let i = 0; i < 60; i++) {
      assert.ok(view.width(detail) <= detail);
      view.record(7);
    }
    assert.equal(view.width(detail), detail);
  }
  view.record(80);
  for (let i = 0; i < 20; i++) view.record(i % 2 ? 14 : 18);
  assert.equal(view.width(1024), 1024);
  for (let i = 0; i < 3; i++) view.record(22);
  assert.equal(view.width(1024), 768);
  for (let i = 0; i < 20; i++) view.record(8);
  assert.equal(view.width(1024), 768);
  for (let i = 0; i < 60; i++) view.record(8);
  assert.equal(view.width(1024), 1024);
});

test('the Mandelbulb backdrop needs no ink on either paper', () => {
  const model = scenes.find((entry) => entry.id === 'mandelbulb').create();
  const tone = new ToneMapper();
  try {
    for (const light of [false, true, false]) {
      model.setPolarity(light);
      const { r, g, b } = model.scene.background;
      assert.deepEqual(tone.apply([r, g, b], light), [1, 1, 1]);
    }
  } finally {
    releaseScene(model);
  }
});

test('deep rays retain subpixel offsets and clear the reference on a miss or reset', () => {
  const entry = scenes.find((e) => e.id === 'mandelbulb');
  const stage = new Stage({});
  stage.model = entry.create();
  try {
    stage.model.update(0);
    const orbit = Array.from({ length: iterations + 2 }, () => new Vector4());
    const sample = (zoom, x) => {
      const camera = stage.framedCamera([0, 0, zoom, x, 0.094, 0]);
      referenceOrbit(camera, 768, orbit);
      return new Vector3().copy(orbit[0]).applyMatrix4(camera.matrixWorldInverse);
    };
    const zoom = entry.maxZoom;
    const p = sample(zoom, 0.11);
    assert.ok(orbit[0].w > 0 && orbit[0].w <= iterations);
    assert.ok(orbit.every((v) => v.toArray().every(Number.isFinite)));
    assert.ok(Math.hypot(p.x, p.y) < 1e-14);
    const dx = 0.25 / (1024 * zoom);
    const original = orbit[0].clone();
    sample(zoom, 0.11 + dx);
    const shift = new Vector3().subVectors(orbit[0], original);
    const right = new Vector3(1, 0, 0).applyQuaternion(stage.model.camera.quaternion);
    assert.ok(Math.abs(shift.dot(right) / 3.56 - dx) < 1e-14);
    sample(zoom, 0.5);
    assert.equal(orbit[0].w, 0);
    sample(zoom, 0.11);
    sample(1, 0);
    assert.equal(orbit[0].w, 0);
  } finally {
    releaseScene(stage.model);
  }
});

test('the tower has distant ruins on both sides throughout a full orbit', () => {
  const stage = new Stage({});
  const model = scenes.find((entry) => entry.id === 'tower').create();
  stage.model = model;
  try {
    model.update(0);
    model.scene.updateMatrixWorld(true);
    const shore = model.scene.getObjectByName('Distant ruins');
    // Sample the highest point above the mist in each degree of the skyline.
    const skyline = new Map();
    const point = new Vector3();
    let nearest = Infinity;
    for (const mesh of shore.children) {
      const positions = mesh.geometry.attributes.position;
      for (let i = 0; i < positions.count; i++) {
        point.fromBufferAttribute(positions, i).applyMatrix4(mesh.matrixWorld);
        nearest = Math.min(nearest, point.x ** 2 + point.z ** 2);
        const bearing = Math.round((Math.atan2(point.x, point.z) * 180) / Math.PI);
        if (point.y > (skyline.get(bearing)?.y ?? 0)) skyline.set(bearing, point.clone());
      }
    }
    assert.ok(nearest > model.focusDistance ** 2, 'the shore must lie outside the camera orbit');

    for (let degrees = 0; degrees < 360; degrees++) {
      const camera = stage.framedCamera([(degrees * Math.PI) / 180, 0, 1, 0, 0, 0]);
      let left = false,
        right = false;
      for (const peak of skyline.values()) {
        const { x, y, z } = point.copy(peak).project(camera);
        // Exclude the central keep and the outer margins that fade into paper.
        if (z < 0 || z > 1 || Math.abs(y) > 0.9 || Math.abs(x) > 0.83) continue;
        if (x < -0.3) left = true;
        if (x > 0.3) right = true;
      }
      assert.ok(left && right, `gap in the tower skyline at ${degrees}°`);
    }
  } finally {
    releaseScene(model);
  }
});
