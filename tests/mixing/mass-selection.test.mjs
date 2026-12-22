import test from 'node:test';
import assert from 'node:assert/strict';
import { selectMassPrefix } from '../../src/mixing/spacetime-transport.js';
import { random } from '../../src/geometry/engine.js';

test('partial mass selection matches stable full sorts including ties and adversarial orders', () => {
  const rng = random(58);
  for (const n of [0, 1, 13, 513, 2048, 16384])
    for (const kind of ['random', 'ties', 'ascending', 'descending', 'organ-pipe']) {
      const raw = new Float32Array(n * 4);
      for (let i = 0; i < n; i++)
        raw[4 * i] =
          kind === 'random'
            ? rng()
            : kind === 'ties'
              ? i % 4
              : kind === 'ascending'
                ? i
                : kind === 'descending'
                  ? n - i
                  : Math.min(i, n - i);
      // Match the solver contract: indices collected in ascending site order.
      const ids = Array.from({ length: n }, (_, i) => i);
      for (const descending of [false, true])
        for (const k of [0, 1, Math.floor(n * 0.06), Math.floor(n / 2), n, n + 1]) {
          const expected = ids
            .slice()
            .sort((a, b) => (descending ? -1 : 1) * (raw[4 * a] - raw[4 * b]))
            .slice(0, k);
          assert.deepEqual(
            selectMassPrefix(ids.slice(), k, raw, descending),
            expected,
            `${kind}, n=${n}, k=${k}, descending=${descending}`
          );
        }
    }
});
