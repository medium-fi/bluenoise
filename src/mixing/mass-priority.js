// Lazy equivalent of the stable descending mass sort used for birth parents.
// Build once in O(n), then pay O(log n) only for parents actually visited.
// A smaller original index wins ties, matching stable Array.sort semantics.
export class MassPriority {
  constructor() {
    this.heap = new Uint32Array(0);
    this.length = 0;
  }
  reset(raw, count) {
    if (!Number.isInteger(count) || count < 0 || raw.length < 4 * count)
      throw Error('Invalid mass priority dimensions');
    if (this.heap.length < count)
      this.heap = new Uint32Array(2 ** Math.ceil(Math.log2(Math.max(1, count))));
    this.raw = raw;
    this.length = count;
    for (let i = 0; i < count; i++) {
      if (!Number.isFinite(raw[4 * i])) throw Error('Nonfinite cell mass');
      this.heap[i] = i;
    }
    for (let i = (count >> 1) - 1; i >= 0; i--) this.sift(i);
    return this;
  }
  before(a, b) {
    const x = this.raw[4 * a],
      y = this.raw[4 * b];
    return x > y || (x === y && a < b);
  }
  sift(root) {
    const { heap, length } = this,
      value = heap[root];
    let child = 2 * root + 1;
    while (child < length) {
      if (child + 1 < length && this.before(heap[child + 1], heap[child])) child++;
      if (this.before(value, heap[child])) break;
      heap[root] = heap[child];
      root = child;
      child = 2 * root + 1;
    }
    heap[root] = value;
  }
  pop() {
    if (!this.length) return -1;
    const value = this.heap[0];
    this.length--;
    if (this.length) {
      this.heap[0] = this.heap[this.length];
      this.sift(0);
    }
    return value;
  }
  *[Symbol.iterator]() {
    while (this.length) yield this.pop();
  }
}
