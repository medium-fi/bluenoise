import { test } from 'node:test';
import assert from 'node:assert/strict';
import { wren } from '../../src/scenes/wren.js';
import { releaseScene } from '../../src/scenes/stage.js';
import { Vector3 } from 'three/webgpu';

test('the wren uses procedural surfaces, bends at the throat, and keeps its feet fixed', async () => {
  const model = await wren(),
    { scene, camera } = model;
  try {
    const parts = [],
      maps = new Set();
    let faces = 0;
    scene.traverse((o) => {
      if (!o.isMesh) return;
      parts.push(o);
      if (o.material.map) maps.add(o.material.map);
      const g = o.geometry;
      faces += (g.index?.count ?? g.attributes.position.count) / 3;
      for (const a of [...Object.values(g.attributes), ...(g.morphAttributes.position ?? [])]) {
        assert.ok(a.array.every(Number.isFinite), o.name);
      }
    });
    assert.ok(faces > 1000000);
    assert.equal(maps.size, 3);
    for (const map of maps) assert.ok(map.isDataTexture);
    const feet = parts.find((o) => o.name.includes('feet'));
    const keel = scene.getObjectByName('Keel');
    const neck = scene.getObjectByName('Neck');
    const throat = parts.find((o) => o.morphTargetInfluences);
    const angle = new Set(),
      puff = new Set();
    scene.updateMatrixWorld(true);
    const origin = feet.matrixWorld.clone();
    for (let i = 0; i < 150; i++) {
      model.update(i / 10, false);
      model.view((2 * Math.PI * i) / 150, 0.06, 1, [0, 0, 0]);
      scene.updateMatrixWorld(true);
      camera.updateMatrixWorld();
      assert.ok(feet.matrixWorld.equals(origin));
      assert.ok(camera.matrixWorldInverse.elements.every(Number.isFinite));
      assert.ok(keel.matrixWorld.elements.every(Number.isFinite));
      angle.add(neck.rotation.z.toFixed(2));
      puff.add(throat.morphTargetInfluences[0].toFixed(2));
    }
    assert.ok(angle.size > 12 && puff.size > 15);
    model.view(0, 0, 2, [1, 1, 0]);
    camera.updateMatrixWorld();
    assert.ok(new Vector3(1, 1, 0).project(camera).setZ(0).length() < 1e-6);
  } finally {
    releaseScene(model);
  }
});

test('the fan closes into the perched pose and the cactus follows the selected season', async () => {
  const model = await wren();
  try {
    const { scene } = model;
    const tail = scene.getObjectByName('Rectrices');
    const cover = scene.getObjectByName('Upper tail coverts');
    const fruit = scene.getObjectByName('Opuntia · ripe fruit');
    const cluster = scene.getObjectByName('Opuntia · upper fruit');
    const flower = scene.getObjectByName('Opuntia · perianth');
    const stigma = scene.getObjectByName('Opuntia · stamens and stigma');
    const buds = scene.getObjectByName('Opuntia · buds and flower base');
    const parts = () => [flower, stigma, buds, fruit, cluster].map((m) => m.visible);
    model.update(0, false);
    assert.deepEqual(parts(), [true, true, true, true, false]);
    const tip = new Vector3();
    const outer = tail.geometry.attributes.position.count - 1;
    assert.equal(tail.morphTargetInfluences[0], 0);
    assert.equal(cover.morphTargetInfluences[0], 0);
    model.update(5.93, false, 'spring');
    assert.deepEqual(parts(), [true, true, true, false, false]);
    assert.equal(tail.morphTargetInfluences[0], 1);
    assert.equal(cover.morphTargetInfluences[0], 1);
    assert.ok(tail.rotation.z > 1);
    model.update(6, false, 'summer');
    assert.deepEqual(parts(), [false, false, false, true, true]);
    let prev = -1;
    for (let j = 0; j <= 300; j++) {
      model.update(j / 20, false);
      scene.updateMatrixWorld(true);
      tail.getVertexPosition(outer, tip).applyMatrix4(tail.matrixWorld);
      assert.ok(tip.toArray().every(Number.isFinite));
      const angle = tail.rotation.z;
      if (j > 0) assert.ok(Math.abs(angle - prev) < 0.16);
      prev = angle;
    }
    scene.traverse((m) => {
      if (!m.material?.map) return;
      const { uv, position } = m.geometry.attributes;
      assert.equal(uv.count, position.count);
      assert.ok(
        uv.array.every((n) => Number.isFinite(n) && n >= 0 && n <= 1),
        m.name
      );
    });
  } finally {
    releaseScene(model);
  }
});

test('individual rectrices, moving scapulars and fully modeled spine clusters', async () => {
  const model = await wren();
  try {
    const tails = [],
      shoulders = [];
    model.scene.traverse((o) => {
      if (o.name === 'Rectrices') tails.push(o);
      if (o.name === 'Median and lesser coverts') shoulders.push(o);
    });
    assert.equal(tails.length, 2);
    const tiles = new Set();
    for (const { geometry } of tails) {
      const uv = geometry.attributes.uv;
      for (let i = 0; i < uv.count; i++) {
        const col = Math.floor(uv.getX(i) * 13);
        if (col === 1) continue; // rump
        tiles.add(4 * col + Math.floor(uv.getY(i) * 4));
      }
    }
    assert.equal(tiles.size, 12);
    // Just beyond the rump, the short underfeathers must never poke
    // above the upper outline of the long feathers, even mid-fold.
    const under = model.scene.getObjectByName('Undertail coverts');
    const point = new Vector3();
    function top(mesh) {
      let y = -Infinity;
      for (let i = 0; i < mesh.geometry.attributes.position.count; i++) {
        mesh.getVertexPosition(i, point).applyMatrix4(mesh.matrixWorld);
        if (point.x > -1.78 && point.x < -1.62) y = Math.max(y, point.y);
      }
      assert.ok(Number.isFinite(y), mesh.name);
      return y;
    }
    for (let step = 0; step <= 60; step++) {
      const time = step / 4;
      model.update(time, false);
      model.scene.updateMatrixWorld(true);
      assert.ok(top(under) < Math.max(...tails.map(top)), 'tail profile at ' + time);
    }
    assert.equal(shoulders.length, 2);
    for (const [time, fold] of [
      [0, 0],
      [5.93, 1],
      [15, 0],
    ]) {
      model.update(time, false);
      assert.equal(model.tailFold, fold);
      for (const m of shoulders) {
        assert.equal(m.morphTargetInfluences[0], fold);
        const [bend] = m.geometry.morphAttributes.position;
        assert.ok(bend.array.some((v) => v < -0.1));
      }
    }
    const clusters = model.scene.getObjectByName('Opuntia · areoles, spines and glochids');
    assert.ok(clusters.castShadow && clusters.receiveShadow);
    const g = clusters.geometry;
    assert.ok(!clusters.material.map);
    assert.ok(g.attributes.position.count > 10000);
    g.computeBoundingBox();
    assert.ok(g.boundingBox.min.z < 0 && g.boundingBox.max.z > 0.75);
  } finally {
    releaseScene(model);
  }
});

test('the feather tips lift in sequence and scrubbing reproduces the pose', async () => {
  const model = await wren();
  try {
    const mantle = model.scene.getObjectByName('Median and lesser coverts');
    const g = mantle.geometry;
    const pos = g.attributes.position;
    for (const attr of ['position', 'normal']) {
      assert.equal(g.morphAttributes[attr].length, 3);
      for (const key of g.morphAttributes[attr]) {
        assert.equal(key.count, pos.count);
        assert.ok(key.array.every(Number.isFinite));
      }
    }
    const [, front, back] = g.morphAttributes.position;
    const targets = [front, back].map((a) => {
      let max = 0,
        tip = -1,
        roots = 0;
      for (let i = 0; i < a.count; i++) {
        const amount = new Vector3().fromBufferAttribute(a, i).length();
        if (amount > max) {
          max = amount;
          tip = i;
        }
        if (amount < 1e-5) roots++;
      }
      assert.ok(roots > pos.count / 20 && max > 0.03 && max < 0.15);
      return tip;
    });
    assert.ok(pos.getX(targets[0]) > pos.getX(targets[1]));
    const pose = (time) => {
      model.update(time, false);
      return [
        ...mantle.morphTargetInfluences,
        ...targets.flatMap((i) => mantle.getVertexPosition(i, new Vector3()).toArray()),
      ];
    };
    const early = pose(6.09);
    assert.ok(early[1] > early[2]);
    const late = pose(6.48);
    assert.ok(late[2] > late[1]);
    pose(11.2);
    assert.deepEqual(pose(6.09), early);
    const end = pose(15);
    assert.ok(pose(0).every((n, i) => Math.abs(n - end[i]) < 1e-6));
  } finally {
    releaseScene(model);
  }
});
