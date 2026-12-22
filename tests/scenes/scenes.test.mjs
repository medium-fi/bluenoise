import test from 'node:test';
import assert from 'node:assert/strict';
import { Scene } from 'three/webgpu';
import { scenes, Stage } from '../../src/scenes/scenes.js';
import { releaseScene } from '../../src/scenes/stage.js';

test('the studio opens on the wren and offers four scenes, each initially still', () => {
  assert.deepEqual(
    scenes.map((scene) => scene.name),
    ['Cactus wren', 'The tower', 'Mandelbulb', 'Radiolaria']
  );
  for (const entry of scenes) assert.equal(entry.paused, true);
});

for (const { id, create, start = 0 } of scenes) {
  test(`${id} builds, animates and releases its meshes`, async () => {
    const model = await create();
    const { scene, camera } = model;
    const resources = new Set();
    try {
      for (const t of [0, start + 0.25, start + 8]) {
        model.update(t);
        scene.updateMatrixWorld(true);
        camera.updateMatrixWorld(true);
        assert.ok(camera.projectionMatrix.elements.every(Number.isFinite));
        assert.ok(camera.matrixWorldInverse.elements.every(Number.isFinite));
        scene.traverse((node) => {
          assert.ok(node.matrixWorld.elements.every(Number.isFinite), `${node.type} at ${t}s`);
          if (node.isInstancedMesh) assert.ok(node.instanceMatrix.array.every(Number.isFinite));
          if (!node.isMesh) return;
          assert.ok(node.geometry.attributes.position.count > 0);
          resources.add(node.geometry);
          for (const mat of [node.material].flat()) resources.add(mat);
        });
      }
      assert.ok(resources.size > 0);
      // Many instances share a geometry or material. Each should be freed once.
      for (const resource of resources) {
        resource.addEventListener('dispose', () => assert.ok(resources.delete(resource)));
      }
    } finally {
      releaseScene(model);
    }
    assert.equal(resources.size, 0);
  });
}

test('the wren yields between build steps and finishes before shader compilation', async () => {
  const steps = [];
  const stage = new Stage({
    async compileAsync() {
      assert.equal(steps.at(-1), 1);
    },
    dispose() {},
  });
  try {
    await stage.set(scenes[0].create, async (fraction) => {
      assert.ok(fraction > (steps.at(-1) ?? 0) && fraction <= 1);
      await new Promise((resolve) => setImmediate(resolve));
      steps.push(fraction);
    });
    assert.ok(steps.length > 1);
  } finally {
    stage.dispose();
  }
});

test('a failed scene switch releases the candidate and keeps the previous model', async () => {
  const released = [];
  const make = (id) => () => ({
    scene: new Scene(),
    update() {},
    dispose: () => released.push(id),
  });
  const renderer = { async compileAsync() {}, dispose() {} };
  const stage = new Stage(renderer);
  await stage.set(make('first'));
  const first = stage.model;
  renderer.compileAsync = async () => {
    throw new Error('compile failed');
  };
  await assert.rejects(stage.set(make('broken')), /compile failed/);
  assert.equal(stage.model, first);
  assert.deepEqual(released, ['broken']);
  renderer.compileAsync = async () => {};
  await stage.set(make('next'));
  assert.deepEqual(released, ['broken', 'first']);
  stage.dispose();
  assert.deepEqual(released, ['broken', 'first', 'next']);
});
