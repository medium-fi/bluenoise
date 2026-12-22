import test from 'node:test';
import assert from 'node:assert/strict';
import { orientationWorker } from '../../src/studio/orientation-worker.js';

const view = { width: 16, height: 12 };

function fixture() {
  const workers = [],
    requests = [],
    replies = [];
  function create() {
    const worker = {
      postMessage(data, transfer) {
        requests.push(structuredClone(data, { transfer }));
      },
      terminate() {
        this.stopped = true;
      },
    };
    workers.push(worker);
    return worker;
  }
  const palette = orientationWorker(
    create,
    (ids, colors) => replies.push({ ids, colors }),
    assert.fail
  );
  return { palette, workers, requests, replies };
}

test('a color reply keeps the IDs it was requested for while the scene advances', () => {
  const { palette, workers, requests, replies } = fixture();
  const dots = new Float32Array([1, 2, 1]),
    ids = new Uint32Array([7]);
  const colors = new Uint8Array([10, 20, 30]).buffer;
  palette.request(dots, ids, view, true, false);
  palette.request(dots.slice(), new Uint32Array([8]), view, true, false);
  assert.equal(requests.length, 1);
  assert.deepEqual(new Float32Array(requests[0].dots), dots);
  workers[0].onmessage({ data: { type: 'orientation', colors } });
  assert.deepEqual(replies, [{ ids, colors }]);

  // A held frame may arrive in fresh buffers. Reused coordinates can also
  // belong to a newly born dot, which needs its own palette entry.
  palette.request(dots.slice(), ids.slice(), view, true, true);
  assert.equal(requests.length, 1);
  palette.request(dots.slice(), new Uint32Array([8]), view, true, true);
  assert.equal(requests.length, 2);
});

test('reset ignores late replies and errors from the previous source', () => {
  const { palette, workers, replies } = fixture();
  const dots = new Float32Array([1, 2, 1]),
    ids = new Uint32Array([7]);
  palette.request(dots, ids, view, true, true);
  palette.reset();
  assert.equal(workers[0].stopped, true);
  palette.request(dots, ids, view, false, true);
  workers[0].onerror();
  workers[0].onmessage({ data: { type: 'orientation' } });
  assert.deepEqual(replies, []);
  workers[1].onmessage({ data: { type: 'orientation' } });
  assert.equal(replies.length, 1);
});
