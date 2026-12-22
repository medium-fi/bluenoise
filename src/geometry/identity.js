export class IdentityTable {
  build(ids, count) {
    let size = 8;
    while (size < count * 2) size *= 2;
    if (this.keys?.length !== size) {
      this.keys = new Uint32Array(size);
      this.values = new Int32Array(size);
    } else this.keys.fill(0);
    this.mask = size - 1;
    for (let i = 0; i < count; i++) {
      const id = ids[i];
      if (!id) throw Error('Particle IDs must be nonzero');
      let k = Math.imul(id, 0x9e3779b1) & this.mask;
      while (this.keys[k]) {
        if (this.keys[k] === id) throw Error('Duplicate particle ID');
        k = (k + 1) & this.mask;
      }
      this.keys[k] = id;
      this.values[k] = i;
    }
  }
  get(id) {
    if (!this.keys || !id) return -1;
    let k = Math.imul(id, 0x9e3779b1) & this.mask;
    while (this.keys[k]) {
      if (this.keys[k] === id) return this.values[k];
      k = (k + 1) & this.mask;
    }
    return -1;
  }
}
