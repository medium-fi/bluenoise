import assert from 'node:assert/strict';
import test from 'node:test';
import { Vector3 } from 'three/webgpu';
import { radiolaria } from '../../src/scenes/radiolaria.js';
import { releaseScene } from '../../src/scenes/stage.js';

test('Radiolaria has one closed surface with twelve spines and matching internal beams', () => {
  const model = radiolaria();
  try {
    const mesh = model.scene.getObjectByName('Radiolaria');
    const { position, normal } = mesh.geometry.attributes;
    const triangles = mesh.geometry.index.array;
    const radius = new Float32Array(position.count);
    const p = new Vector3();
    for (let i = 0; i < position.count; i++) {
      radius[i] = p.fromBufferAttribute(position, i).length();
      assert.ok(radius[i] > 0 && radius[i] + 0.02 < model.camera.top);
      assert.ok(Math.abs(p.fromBufferAttribute(normal, i).length() - 1) < 1e-5);
    }

    // Each oriented edge must meet exactly one edge in the other direction.
    const edges = new Set();
    for (let i = 0; i < triangles.length; i += 3) {
      for (let k = 0; k < 3; k++) {
        const a = triangles[i + k],
          b = triangles[i + ((k + 1) % 3)];
        edges.add(a * position.count + b);
      }
    }
    assert.equal(edges.size, triangles.length);
    for (const edge of edges) {
      const a = Math.floor(edge / position.count),
        b = edge % position.count;
      assert.ok(edges.has(b * position.count + a));
    }

    // Isolate successive radial bands and count the separate pieces left
    // there. Between shells only the narrow supports should cross the gap.
    function components(low, high) {
      const parent = new Int32Array(position.count).fill(-1);
      let count = 0;
      for (let i = 0; i < radius.length; i++) {
        if (radius[i] > low && radius[i] < high) {
          parent[i] = i;
          count++;
        }
      }
      function root(i) {
        while (parent[i] !== i) {
          parent[i] = parent[parent[i]];
          i = parent[i];
        }
        return i;
      }
      for (let i = 0; i < triangles.length; i += 3) {
        for (let k = 0; k < 3; k++) {
          const a = triangles[i + k],
            b = triangles[i + ((k + 1) % 3)];
          if (parent[a] < 0 || parent[b] < 0) continue;
          const u = root(a),
            v = root(b);
          if (u !== v) {
            parent[v] = u;
            count--;
          }
        }
      }
      return count;
    }
    assert.equal(components(0, Infinity), 1);
    assert.equal(components(0.28, 0.445), 12);
    assert.equal(components(0.6, 1.24), 12);
    assert.equal(components(1.74, Infinity), 12);
    const pose = (seconds) => {
      model.update(seconds);
      mesh.updateMatrixWorld(true);
      return mesh.matrixWorld.toArray();
    };
    const start = pose(0);
    assert.notDeepEqual(pose(19), start);
    assert.ok(pose(76).every((v, i) => Math.abs(v - start[i]) < 1e-6));
  } finally {
    releaseScene(model);
  }
});
