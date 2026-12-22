import test from 'node:test';
import assert from 'node:assert/strict';
import { DotTimeline } from '../../src/print/presentation.js';
const push = (t, points, now, generation = 1) =>
  t.push(
    new Float32Array(points.flatMap((p) => [p[1], p[2] ?? 0.5, 0.01])),
    new Uint32Array(points.map((p) => p[0])),
    now,
    now - 5,
    generation
  );
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-6, `${a} != ${b}`);
test('stable IDs survive compaction and early arrivals rebase continuously', () => {
  const t = new DotTimeline();
  push(
    t,
    [
      [1, 0.1],
      [2, 0.7],
    ],
    10
  );
  push(
    t,
    [
      [2, 0.8],
      [1, 0.2],
    ],
    30
  );
  near(t.sample(40)[0], 0.75);
  near(t.sample(40)[3], 0.15);
  push(
    t,
    [
      [1, 0.3],
      [2, 0.9],
    ],
    40
  );
  near(t.sample(40)[0], 0.15);
  near(t.sample(40)[3], 0.75);
  near(t.sample(50)[0], 0.3);
  near(t.sample(1000)[3], 0.9);
});
test('births split from a displayed parent at fixed radius', () => {
  const t = new DotTimeline();
  push(t, [[1, 0.2]], 10);
  push(
    t,
    [
      [1, 0.4],
      [2, 0.6],
    ],
    30
  );
  near(t.sample(30, 0.01)[3], 0.2);
  near(t.sample(40, 0.01)[3], 0.4);
  assert.equal(t.sample(40, 0.01)[2], t.sample(40, 0.01)[5]);
});
test('deaths retain absolute expiry and meet a moving owner on early updates', () => {
  const t = new DotTimeline();
  push(
    t,
    [
      [1, 0.2],
      [2, 0.4],
    ],
    10
  );
  push(t, [[1, 0.5]], 30);
  assert.equal(t.count, 2);
  const before = t.sample(40).slice();
  push(t, [[1, 0.7]], 40);
  near(t.sample(40)[3], before[3]);
  assert.equal(t.current.expiry[1], 50);
  const limit = new Float32Array(4);
  t.position(0, 50, limit, 0);
  t.position(1, 50, limit, 2);
  near(limit[0], limit[2]);
  assert.equal(t.sample(50).length, 3);
  push(t, [[1, 0.8]], 55);
  assert.equal(t.count, 1);
});
test('death changes owner without jumping when its previous owner dies', () => {
  const t = new DotTimeline();
  push(
    t,
    [
      [1, 0.2],
      [2, 0.3],
      [3, 0.8],
    ],
    10
  );
  push(
    t,
    [
      [1, 0.4],
      [3, 0.7],
    ],
    30
  );
  const old = t.sample(40).slice();
  push(t, [[3, 0.6]], 40);
  near(t.sample(40)[6], old[6]);
  assert.equal(t.current.expiry[2], 50);
  assert.equal(t.current.owner[2], 3);
  const limit = new Float32Array(4);
  t.position(0, 50, limit, 0);
  t.position(2, 50, limit, 2);
  near(limit[0], limit[2]);
});
test('empty snapshots, cuts and reused IDs across generations clear history', () => {
  const t = new DotTimeline();
  push(t, [[1, 0.1]], 10);
  push(t, [[1, 0.9]], 30, 2);
  near(t.sample(30)[0], 0.9);
  push(t, [], 40, 2);
  assert.equal(t.sample(40).length, 0);
  push(t, [[7, 0.4]], 60, 2);
  near(t.sample(60)[0], 0.4);
  push(t, [[8, 0.8]], 80, 2);
  near(t.sample(80)[0], 0.8);
});
test('interpolation is bounded, holds during stalls, and reports effective source time', () => {
  const t = new DotTimeline();
  push(t, [[1, 0.1]], 10);
  push(t, [[1, 0.9]], 210);
  assert.equal(t.duration, 50);
  near(t.sample(260)[0], 0.9);
  near(t.sample(10000)[0], 0.9);
  near(t.sourceTime(235), 105);
  near(t.sourceTime(10000), 205);
  assert.throws(() => push(t, [[1, 0.2]], 200), /Nonmonotonic/);
  assert.throws(
    () =>
      push(
        t,
        [
          [1, 0.2],
          [1, 0.3],
        ],
        300
      ),
    /Duplicate/
  );
});
test('rapid turnover cannot prolong dead tracks indefinitely', () => {
  const t = new DotTimeline();
  push(
    t,
    [
      [1, 0.1],
      [2, 0.5],
    ],
    0
  );
  for (let i = 1; i < 1000; i++) {
    push(
      t,
      [
        [1, 0.1],
        [i + 2, 0.5],
      ],
      i
    );
    assert.ok(t.count <= 10);
  }
  assert.equal(t.sample(2000).length, 6);
});
test('nearest birth parent respects the rectangular display aspect', () => {
  const t = new DotTimeline();
  push(
    t,
    [
      [1, 0.4, 0.1],
      [2, 0.1, 0.4],
    ],
    10
  );
  // Distance from (.1,.1) is .3 horizontally, but .225 vertically.
  push(
    t,
    [
      [1, 0.4, 0.1],
      [2, 0.1, 0.4],
      [3, 0.1, 0.1],
    ],
    30
  );
  near(t.sample(30)[6], 0.1);
  near(t.sample(30)[7], 0.4);
});
test('a stable population reuses bounded storage and follows constant velocity', () => {
  const t = new DotTimeline();
  push(t, [[1, 0.1]], 10);
  push(t, [[1, 0.2]], 30);
  const a = t.current;
  push(t, [[1, 0.3]], 50);
  const b = t.current;
  for (let i = 4; i < 20; i++) {
    push(t, [[1, i * 0.1]], i * 20 - 10);
    near(t.sample(i * 20)[0], (i - 0.5) * 0.1);
    assert.ok(t.current === a || t.current === b);
  }
  assert.ok(a.capacity <= 16 && b.capacity <= 16);
});
test('adaptive cadence covers slow updates without extrapolating or changing marks', () => {
  const t = new DotTimeline({ maxDurationMs: 120, adaptiveCadence: true });
  push(t, [[1, 0.1]], 0);
  push(t, [[1, 0.2]], 80);
  assert.equal(t.duration, 80);
  for (let now = 90; now < 160; now += 10) {
    near(t.sample(now, 0.01)[0], 0.1 + (0.1 * (now - 80)) / 80);
    near(t.sample(now, 0.01)[2], 0.01);
  }
  push(t, [[1, 0.3]], 160);
  near(t.sample(160)[0], 0.2);
  push(t, [[1, 0.4]], 220);
  const before = t.sample(230)[0];
  push(t, [[1, 0.5]], 230);
  near(t.sample(230)[0], before);
  assert.ok(t.duration > 10 && t.duration <= 120);
  push(t, [[1, 0.6]], 500);
  assert.equal(t.duration, 120);
  near(t.sample(1000)[0], 0.6);
  assert.ok(t.sourceTime(550) <= 495);
  t.reset();
  assert.equal(t.cadence, null);
});
test('steady 80 ms solves no longer spend the end of each interval holding', () => {
  const fixed = new DotTimeline({ maxDurationMs: 48 }),
    adaptive = new DotTimeline({ maxDurationMs: 120, adaptiveCadence: true });
  let fixedHolds = 0,
    adaptiveHolds = 0,
    samples = 0;
  for (let frame = 0; frame < 30; frame++) {
    const now = 80 * frame,
      points = [[1, 0.1 + frame * 0.01]];
    push(fixed, points, now);
    push(adaptive, points, now);
    if (!frame) continue;
    for (let elapsed = 0; elapsed < 80; elapsed += 1000 / 60) {
      samples++;
      fixedHolds += elapsed >= fixed.duration;
      adaptiveHolds += elapsed >= adaptive.duration;
    }
  }
  assert.ok(fixedHolds / samples >= 0.3);
  assert.equal(adaptiveHolds, 0);
});
