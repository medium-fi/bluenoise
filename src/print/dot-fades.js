import { IdentityTable } from './presentation.js';
import { NeighborMotion } from './neighbor-motion.js';

// The preview keeps the solved x,y positions and a signed opacity phase.
// Arrivals run from 0 to 1, departures from -1 to 0. Neighbor offsets are
// display-only and never enter the next solve or the exported print.
const duration = 96;
const cols = 64,
  rows = 48;
const bin = (x, size) => Math.max(0, Math.min(size - 1, Math.floor(x * size)));
const cell = (x, y) => 3 * (bin(y, rows) * cols + bin(x, cols));

export class DotFades {
  constructor() {
    this.motion = new NeighborMotion();
    this.lookup = new IdentityTable();
    this.flow = new Float32Array(cols * rows * 3);
    this.version = 0;
    this.reset();
  }
  reset() {
    this.offsets = null;
    this.ids = null;
    this.receivedAt = null;
    this.count = 0;
    this.until = 0;
    this.advance = 0;
  }
  step(now) {
    return this.advance + Math.max(0, now - this.receivedAt) / duration;
  }
  residual(now) {
    return this.offsets ? Math.max(0, 1 - Math.max(0, now - this.receivedAt) / this.span) : 0;
  }
  opacity(i, now) {
    const phase = this.vertices[3 * i + 2];
    const t = Math.min(
      1,
      Math.max(0, phase < 0 ? -phase - this.step(now) : phase + this.step(now))
    );
    return t * t * (3 - 2 * t);
  }
  push(dots, ids, now) {
    const n = ids.length,
      old = this.vertices,
      alive = this.ids?.length ?? 0;
    if (dots.length !== n * 3 || !Number.isFinite(now))
      throw Error('Invalid presentation snapshot');
    const step = this.step(now);
    const continuous = n && alive && now - this.receivedAt < 3 * duration;
    const size = 3 * (n + (continuous ? this.count : 0));
    if (!this.spare || this.spare.length < size)
      this.spare = new Float32Array(Math.ceil(1.2 * size));
    const next = this.spare;
    next.set(dots);
    let count = n,
      remaining = 0,
      shared = 0;
    if (continuous) {
      this.motion.prepare(n);
      this.lookup.build(ids, n);
      this.flow.fill(0);
      for (let i = 0; i < n; i++) next[3 * i + 2] = 0;
      for (let i = 0; i < this.count; i++) {
        const k = 3 * i,
          x = old[k],
          y = old[k + 1],
          phase = old[k + 2];
        const j = i < alive ? this.lookup.get(this.ids[i]) : -1;
        const t = i < alive ? Math.min(1, phase + step) : -phase - step;
        if (j >= 0) {
          this.motion.previous[j] = k;
          shared++;
          next[3 * j + 2] = t;
          remaining = Math.max(remaining, 1 - t);
          const b = cell(x, y);
          this.flow[b] += next[3 * j] - x;
          this.flow[b + 1] += next[3 * j + 1] - y;
          this.flow[b + 2]++;
        } else if (t > 0) {
          // Reverse a partial arrival at its current strength. Subsequent
          // snapshots consume the remaining time without restarting it.
          const p = 3 * count++;
          next[p] = x;
          next[p + 1] = y;
          next[p + 2] = -t;
          remaining = Math.max(remaining, t);
        }
      }
    }
    if (!shared) {
      count = n;
      remaining = 0;
      for (let i = 0; i < n; i++) next[3 * i + 2] = 1;
    } else {
      if (shared < n) remaining = 1;
      // Carry the last trace of ink with its neighbors through a pan.
      // Only disappearing marks use this local mean displacement.
      for (let i = n; i < count; i++) {
        const k = 3 * i,
          b = cell(next[k], next[k + 1]),
          weight = this.flow[b + 2];
        if (!weight) continue;
        next[k] += this.flow[b] / weight;
        next[k + 1] += this.flow[b + 1] / weight;
      }
    }
    this.spare = this.buffer;
    this.buffer = next;
    this.vertices = next.subarray(0, 3 * count);
    this.ids = ids;
    this.count = count;
    const interval = now - this.receivedAt;
    this.receivedAt = now;
    // A few isolated changes get the entire ramp. When thousands turn over
    // together, start farther along it to keep up with the new ink density.
    // Count only this solve's events, never the tail of a previous fade.
    const events = shared ? n + alive - 2 * shared : 0;
    const scale = Math.max(32, 0.015 * Math.max(n, alive));
    this.advance = (events / (scale + events)) ** 2;
    this.until = now + Math.max(0, remaining - this.advance) * duration;
    // Only the local change in spacing is played out over one input interval.
    // Finish by the end of the fade, even if the camera stops delivering frames.
    this.span = Math.min(40, interval, this.until - now);
    this.offsets =
      this.span > 0 && dots[2] > 0 && this.advance < 0.5
        ? this.motion.build(this.vertices, old, n, dots[2], this.advance)
        : null;
    this.version++;
  }
}
