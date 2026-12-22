import { StippleEngine } from './engine.js';
const qualityClamp = (v, a, b) => Math.max(a, Math.min(b, v));
// Deterministic fractional ownership near the nearest power-cell boundary.
// This is a two-cell quadrature approximation, not exact polygon integration.
export function boundaryFraction(gap, separation, width = 0.75) {
  return separation > 1e-9 ? qualityClamp(0.5 - gap / (4 * separation * width), 0, 0.5) : 0;
}
export class ContinuousEngine extends StippleEngine {
  finish() {
    // A power cell can vanish even on nonwhite input. Without a local weight
    // repair it has no centroid, and bounded dual steps may leave it stranded.
    this.starved ??= new Uint16Array(this.count);
    this.starvedIds ??= new Uint32Array(this.count);
    const target = this.totalMass / Math.max(1, this.activeCount),
      recover = [];
    for (let i = 0; i < this.activeCount; i++) {
      if (this.starvedIds[i] !== this.ids[i]) {
        this.starved[i] = 0;
        this.starvedIds[i] = this.ids[i];
      }
      this.starved[i] =
        this.mass[i] < target * 0.01 &&
        this.densityAt(this.points[i * 2], this.points[i * 2 + 1]) > 0.001
          ? Math.min(65535, this.starved[i] + 1)
          : 0;
      if (this.starved[i] >= 12) recover.push(i);
    }
    this.metrics.recoveredCells = 0;
    if (recover.length) {
      recover.sort((a, b) => this.starved[b] - this.starved[a]);
      recover.length = Math.min(recover.length, Math.max(8, Math.ceil(this.activeCount * 0.001)));
      this.birthIndex.build(this.points, this.powers, this.activeCount);
      for (const i of recover) {
        const x = Math.floor(this.points[i * 2]) + 0.5,
          y = Math.floor(this.points[i * 2 + 1]) + 0.5;
        const power = this.insertionPower(x, y, -1, this.birthIndex);
        if (power > this.powers[i]) {
          this.powers[i] = power;
          this.metrics.recoveredCells++;
        }
        this.starved[i] = 0;
      }
      // The restored envelope is <= the existing maximum power, so the index's
      // stopping bound remains valid throughout these in-place weight edits.
    }
    return super.finish();
  }
  accumulateContinuous() {
    this.bm.fill(0);
    this.bx.fill(0);
    this.by.fill(0);
    this.index.build(this.points, this.powers, this.activeCount);
    const pair = new Float64Array(4),
      w = this.width,
      h = this.height;
    let cost = 0;
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const rho = this.density[y * w + x];
        if (rho <= 0) continue;
        const px = x + 0.5,
          py = y + 0.5;
        this.index.nearestPair(px, py, pair);
        const i = pair[0],
          j = pair[1];
        const separation =
          j < 0
            ? 0
            : Math.hypot(
                this.points[i * 2] - this.points[j * 2],
                this.points[i * 2 + 1] - this.points[j * 2 + 1]
              );
        const f = j < 0 ? 0 : boundaryFraction(pair[3] - pair[2], separation);
        const a = rho * (1 - f),
          b = rho * f;
        // Integrate the first moments of the two portions too. Sending both
        // portions to the pixel center makes subpixel sites collapse together.
        const transfer = b * (1 - f) * 0.75;
        const tx = b ? (transfer * (this.points[j * 2] - this.points[i * 2])) / separation : 0;
        const ty = b
          ? (transfer * (this.points[j * 2 + 1] - this.points[i * 2 + 1])) / separation
          : 0;
        this.bm[i] += a;
        this.bx[i] += px * a - tx;
        this.by[i] += py * a - ty;
        cost += a * ((px - this.points[i * 2]) ** 2 + (py - this.points[i * 2 + 1]) ** 2);
        if (b) {
          this.bm[j] += b;
          this.bx[j] += px * b + tx;
          this.by[j] += py * b + ty;
          cost += b * ((px - this.points[j * 2]) ** 2 + (py - this.points[j * 2 + 1]) ** 2);
        }
      }
    return cost / this.totalMass;
  }
  updateContinuousWeights() {
    const n = this.activeCount,
      target = this.totalMass / n,
      area = (this.width * this.height) / n,
      average = this.totalMass / (this.width * this.height);
    let mean = 0;
    for (let i = 0; i < n; i++) {
      const rho = this.densityAt(this.points[i * 2], this.points[i * 2 + 1]);
      const scale = Math.min(area * 4, target / Math.max(rho, average * 0.15));
      const delta = 0.2 * scale * qualityClamp(1 - this.bm[i] / target, -2, 1);
      this.powers[i] += delta;
      mean += this.powers[i];
    }
    for (let i = 0; i < n; i++) this.powers[i] -= mean / n;
  }
  tidy({ cycles = 2 } = {}) {
    if (!this.activeCount) return;
    const passes = 4;
    for (let cycle = 0; cycle < cycles; cycle++) {
      for (let pass = 0; pass < passes; pass++) {
        this.metrics.transportCost = this.accumulateContinuous();
        this.updateContinuousWeights();
      }
      this.mass.set(this.bm);
      this.sx.set(this.bx);
      this.sy.set(this.by);
      this.moveToStatistics(0.65, (1.25 * this.width) / 256);
    }
    const target = this.totalMass / this.activeCount;
    let error = 0;
    for (let i = 0; i < this.activeCount; i++) error += (this.mass[i] / target - 1) ** 2;
    this.metrics.capacityRms = Math.sqrt(error / this.activeCount);
    this.metrics.batches = cycles * passes;
  }
  measureContinuous() {
    if (!this.activeCount) return { capacityRms: 0, transportCost: 0 };
    const transportCost = this.accumulateContinuous(),
      target = this.totalMass / this.activeCount;
    let error = 0;
    for (let i = 0; i < this.activeCount; i++) error += (this.bm[i] / target - 1) ** 2;
    return { capacityRms: Math.sqrt(error / this.activeCount), transportCost };
  }
}
