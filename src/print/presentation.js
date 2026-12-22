import { IdentityTable } from '../geometry/identity.js';
import { SpatialIndex } from '../geometry/engine.js';
export { IdentityTable };

// Display-only interpolation: the solver and its quality measurements never use
// these positions. No extrapolation. A late solve holds its last endpoint.
const fraction = (elapsed, duration) =>
  duration > 0 ? Math.max(0, Math.min(1, elapsed / duration)) : 1;
function storage(capacity) {
  return {
    capacity,
    data: new Float32Array(capacity * 6),
    ids: new Uint32Array(capacity),
    expiry: new Float64Array(capacity),
    owner: new Uint32Array(capacity),
  };
}
function indexOfPositions(xy, count) {
  const index = new SpatialIndex(1, 0.75, Math.max(1, count));
  index.build(xy, null, count);
  return index;
}
export class DotTimeline {
  constructor({ maxDurationMs = 50, adaptiveCadence = false } = {}) {
    if (!(maxDurationMs >= 8 && Number.isFinite(maxDurationMs)))
      throw Error('Invalid interpolation duration');
    this.maxDurationMs = maxDurationMs;
    this.adaptiveCadence = adaptiveCadence;
    this.oldLookup = new IdentityTable();
    this.newLookup = new IdentityTable();
    this.version = 0;
    this.reset();
  }
  reset() {
    this.count = 0;
    this.alive = 0;
    this.receivedAt = null;
    this.generation = null;
    this.cadence = null;
    this.cadenceDeviation = 0;
    this.version++;
  }
  elapsed(now) {
    return Math.max(0, now - this.receivedAt);
  }
  sourceTime(now) {
    return (
      this.sourceStart +
      (this.sourceEnd - this.sourceStart) * fraction(this.elapsed(now), this.duration)
    );
  }
  position(i, now, out, offset) {
    const d = this.current.data,
      k = i * 6,
      t = fraction(this.elapsed(now), d[k + 4]);
    out[offset] = d[k] + (d[k + 2] - d[k]) * t;
    out[offset + 1] = d[k + 1] + (d[k + 3] - d[k + 1]) * t;
  }
  push(dots, ids, now, sourceTime, generation) {
    const n = ids.length;
    if (dots.length !== n * 3 || !Number.isFinite(now) || !Number.isFinite(sourceTime))
      throw Error('Invalid presentation snapshot');
    if (this.generation !== generation) this.reset();
    if (this.receivedAt !== null && (now < this.receivedAt || sourceTime < this.sourceEnd))
      throw Error('Nonmonotonic presentation snapshot');
    // Most mixing updates retain IDs and their slot order. They inherit the
    // preceding snapshot's uniqueness check and need neither hash-table rebuild.
    const stable =
      n === this.alive &&
      n === this.count &&
      this.receivedAt !== null &&
      ids.every((id, i) => id === this.current.ids[i]);
    let shared = stable ? n : 0;
    if (!stable) {
      this.newLookup.build(ids, n);
      this.oldLookup.build(this.current?.ids ?? [], this.alive);
      for (let i = 0; i < n; i++) shared += Number(this.oldLookup.get(ids[i]) >= 0);
    }
    const cut = !this.alive || !n || !shared;
    const oldSource = cut ? sourceTime : this.sourceTime(now);
    const interval = cut ? 0 : Math.max(8, now - this.receivedAt);
    if (cut) {
      this.cadence = null;
      this.cadenceDeviation = 0;
    } else {
      if (this.cadence === null) this.cadence = interval;
      const difference = interval - this.cadence;
      this.cadence += 0.2 * difference;
      this.cadenceDeviation += 0.2 * (Math.abs(difference) - this.cadenceDeviation);
    }
    // Cover the observed solve cadence instead of finishing every slow update
    // early and standing still. The bounded jitter allowance trades display
    // latency for fewer holds, without extrapolating or feeding the solver.
    const predicted =
      this.adaptiveCadence && !cut
        ? Math.max(interval, this.cadence + 2 * this.cadenceDeviation)
        : interval;
    const duration = cut ? 0 : Math.min(this.maxDurationMs, predicted);
    // Removed tracks have an absolute expiry; new arrivals cannot prolong them.
    let pendingDeaths = 0;
    if (!cut)
      for (let i = this.alive; i < this.count; i++)
        pendingDeaths += Number(this.current.expiry[i] > now);
    const required = n + (cut ? 0 : this.alive - shared + pendingDeaths);
    if (!this.spare || this.spare.capacity < required)
      this.spare = storage(Math.max(16, Math.ceil(required * 1.25)));
    const next = this.spare,
      old = this.current;
    const xyLength = Math.max(n, this.count) * 2;
    if (!this.oldXY || this.oldXY.length < xyLength) {
      this.oldXY = new Float32Array(xyLength);
      this.newXY = new Float32Array(xyLength);
    }
    let oldIndex, newIndex;
    if (!cut && shared !== n) {
      for (let i = 0; i < this.alive; i++) {
        this.position(i, now, this.oldXY, i * 2);
        this.oldXY[i * 2 + 1] *= 0.75;
      }
      oldIndex = indexOfPositions(this.oldXY, this.alive);
    }
    const hasDeaths = !cut && (shared !== this.alive || this.count !== this.alive);
    if (hasDeaths) {
      for (let i = 0; i < n; i++) {
        this.newXY[i * 2] = dots[i * 3];
        this.newXY[i * 2 + 1] = dots[i * 3 + 1] * 0.75;
      }
      newIndex = indexOfPositions(this.newXY, n);
    }
    const stableFraction = stable ? fraction(this.elapsed(now), this.duration) : 0;
    for (let i = 0; i < n; i++) {
      const k = i * 6,
        j = stable ? i : this.oldLookup.get(ids[i]);
      if (cut) {
        next.data[k] = dots[i * 3];
        next.data[k + 1] = dots[i * 3 + 1];
      } else if (stable) {
        next.data[k] = old.data[k] + (old.data[k + 2] - old.data[k]) * stableFraction;
        next.data[k + 1] = old.data[k + 1] + (old.data[k + 3] - old.data[k + 1]) * stableFraction;
      } else if (j >= 0) this.position(j, now, next.data, k);
      else this.position(oldIndex.nearest(dots[i * 3], dots[i * 3 + 1] * 0.75), now, next.data, k);
      next.data[k + 2] = dots[i * 3];
      next.data[k + 3] = dots[i * 3 + 1];
      next.data[k + 4] = duration;
      next.data[k + 5] = 0;
      next.ids[i] = ids[i];
      next.expiry[i] = 0;
      next.owner[i] = 0;
    }
    let count = n;
    if (hasDeaths)
      for (let i = 0; i < this.count; i++) {
        if (this.newLookup.get(old.ids[i]) >= 0) continue;
        const expiry = i < this.alive ? now + duration : old.expiry[i];
        if (expiry <= now) continue;
        const k = count * 6,
          remaining = expiry - now;
        this.position(i, now, next.data, k);
        let owner = this.newLookup.get(old.owner[i]);
        if (owner < 0) owner = newIndex.nearest(next.data[k], next.data[k + 1] * 0.75);
        const p = owner * 6,
          t = fraction(remaining, duration);
        next.data[k + 2] = next.data[p] + (next.data[p + 2] - next.data[p]) * t;
        next.data[k + 3] = next.data[p + 1] + (next.data[p + 3] - next.data[p + 1]) * t;
        next.data[k + 4] = remaining;
        next.data[k + 5] = 1;
        next.ids[count] = old.ids[i];
        next.expiry[count] = expiry;
        next.owner[count] = ids[owner];
        count++;
      }
    this.spare = old;
    this.current = next;
    this.count = count;
    this.alive = n;
    this.duration = duration;
    this.receivedAt = now;
    this.sourceStart = oldSource;
    this.sourceEnd = sourceTime;
    this.generation = generation;
    this.version++;
    this.tracks = next.data.subarray(0, count * 6);
    return { cut, births: cut ? n : n - shared, deaths: cut ? 0 : count - n };
  }
  sample(now, radius = 0, colors = null) {
    this.sampledColors = colors;
    if (colors && this.alive < this.count) {
      if (!this.colorScratch || this.colorScratch.length < colors.length)
        this.colorScratch = new Uint8Array(colors.length);
      this.sampledColors = this.colorScratch;
    }
    if (!this.sampleBuffer || this.sampleBuffer.length < this.count * 3)
      this.sampleBuffer = new Float32Array(this.count * 3);
    let count = 0;
    for (let i = 0; i < this.count; i++) {
      if (i >= this.alive && now >= this.current.expiry[i]) continue;
      if (colors && this.sampledColors !== colors)
        for (let k = 0; k < 3; k++) this.colorScratch[count * 3 + k] = colors[i * 3 + k];
      this.position(i, now, this.sampleBuffer, count * 3);
      this.sampleBuffer[count * 3 + 2] = radius;
      count++;
    }
    if (colors && this.sampledColors !== colors)
      this.sampledColors = this.colorScratch.subarray(0, count * 3);
    return this.sampleBuffer.subarray(0, count * 3);
  }
}
