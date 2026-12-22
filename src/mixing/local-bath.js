// The fraction of old ink that survives times the fraction of new ink it
// supplies. Compute these on the existing 8 x 8 source samples per tile.
// An empty region has no opinion about the velocity of a passing point.
export function localMemory(grid, before, after, engine, memory) {
  const { cols, rows, w, h } = grid;
  const tile = new Float64Array(cols * rows);
  for (let i = 0; i < tile.length; i++) {
    let common = 0;
    for (let k = 64 * i; k < 64 * (i + 1); k++)
      common += Math.min(before.micro[k], after.micro[k]);
    const a = before.patches[i].mass,
      b = after.patches[i].mass;
    tile[i] = a && b ? Math.min(1, (common / a) * (common / b)) : a || b ? 0 : 1;
  }
  // Interpolate at the transported positions. No cell boundaries in the
  // drag field, and no dependence on the current velocities.
  for (let i = 0; i < engine.activeCount; i++) {
    const x = Math.min(cols - 1, Math.max(0, engine.points[2 * i] / w - 0.5));
    const y = Math.min(rows - 1, Math.max(0, engine.points[2 * i + 1] / h - 0.5));
    const u = Math.floor(x),
      v = Math.floor(y),
      dx = x - u,
      dy = y - v;
    const lo = cols * v,
      hi = cols * Math.min(rows - 1, v + 1),
      r = Math.min(cols - 1, u + 1);
    const bottom = (1 - dx) * tile[lo + u] + dx * tile[lo + r];
    const top = (1 - dx) * tile[hi + u] + dx * tile[hi + r];
    // Increase the refresh on moving ink while retaining the existing
    // velocity correlation wherever both frames agree.
    const shared = (1 - dy) * bottom + dy * top;
    memory[i] = shared * shared * shared;
  }
  return memory;
}
