// The stop flag follows the weight workspace. Once both residual checks
// pass, queued geometry and linear kernels can skip the rest of the solve.
export function baoabShader(offset) {
  return /* wgsl */ `
// During recovery, update small mass changes from the edge derivative.
// Bound the absolute and net flux so opposing transfers cannot hide a changing cell.
const PARTIAL: u32 = ${offset + 2}u;

@compute @workgroup_size(1)
fn startPatch() {
  work[PARTIAL] = 1.0;
  control[5] = 2.0;
  control[0] = 0.0;
  control[1] = 1.0;
  control[2] = 0.0;
  control[3] = 0.0;
}

@compute @workgroup_size(1)
fn completePatch() {
  work[PARTIAL] = 0.0;
  control[5] = 2.0;
  control[0] = 0.0;
  control[1] = 1.0;
  control[2] = 0.0;
  control[3] = 0.0;
}

@compute @workgroup_size(64)
fn linearMass(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) {
    return;
  }
  let step = work[5u * p.n + i];
  var flux = 0.0;
  var total = 0.0;
  for (var k = 0u; k < 64u; k++) {
    let e = edges[64u * i + k];
    if (e.x < 0.0) {
      break;
    }
    let other = work[5u * p.n + u32(e.x)];
    let dm = e.y * (step - other);
    flux += dm;
    total += abs(dm);
  }
  let imbalance = moments[i].x - p.targetMass + p.ridge * sites[i].z;
  let small = abs(step) < 0.12 && total < 0.025 * p.targetMass && abs(imbalance) < 0.04 * p.targetMass;
  work[PARTIAL + 1u + i] = select(1.0, 0.0, small);
  if (small) {
    moments[i].x += flux;
  }
}

struct Params {
  n: u32, step: u32, seed: u32, weightRate: f32,
  size: vec2f, h: f32, decay: f32, scale: f32, noise: f32,
  ridge: f32, targetMass: f32
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> sites: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> moments: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> work: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> edges: array<vec2f>;
@group(0) @binding(6) var<storage, read> ids: array<u32>;
@group(0) @binding(7) var<storage, read_write> control: array<f32>;

fn hash(x: u32) -> u32 {
  var a = x;
  a = (a ^ (a >> 16u)) * 0x7feb352du;
  a = (a ^ (a >> 15u)) * 0x846ca68bu;
  return a ^ (a >> 16u);
}

fn randomUniform(x: u32) -> f32 {
  return (f32(hash(x) >> 9u) + 0.5) / 8388608.0;
}

fn normal(i: u32) -> vec2f {
  let key = hash(ids[i] ^ p.seed) ^ hash(p.step + 0x9e3779b9u);
  let r = sqrt(-2.0 * log(randomUniform(key)));
  let a = 6.28318530718 * randomUniform(key ^ 0x85ebca6bu);
  return r * vec2f(cos(a), sin(a));
}
// Positions use (x, y) / sqrt(width * height) for an isotropic metric.
// Reflect in normalized coordinates, transforming both the drift and its kick.
fn gradient(i: u32) -> vec2f {
  return -2.0 * p.scale * moments[i].yz * sqrt(p.size.x * p.size.y);
}

fn drift(q: vec2f, v: vec2f) -> vec4f {
  let z = q + 0.5 * p.h * v * (sqrt(p.size.x * p.size.y) / p.size);
  let t = z - 2.0 * floor(z / 2.0);
  return vec4f(select(t, 2.0 - t, t > vec2f(1.0)), v * select(vec2f(1.0), vec2f(-1.0), t > vec2f(1.0)));
}

@compute @workgroup_size(64)
fn begin(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) {
    return;
  }
  let old = state[i];
  let a = drift(sites[i].xy / p.size, old.xy - 0.5 * p.h * old.zw);
  // On a source change the unused previous-weight lane carries the
  // local retention factor. Match the new OU variance at the same temperature.
  var decay = p.decay;
  var noise = p.noise;
  if (control[5] <= -2.0) {
    decay *= sites[i].w;
    noise *= sqrt((1.0 - decay * decay) / (1.0 - p.decay * p.decay));
  }
  let b = drift(a.xy, decay * a.zw + noise * normal(i));
  // Use the change in squared distance to the old centroid when the previous
  // frame has no usable secant, or the displacement is unusually large.
  let delta = b.xy * p.size - sites[i].xy;
  let dw = dot(delta, delta) - 2.0 * dot(delta, moments[i].yz) / max(moments[i].x, p.targetMass * 0.1);
  let secant = 0.84 * (sites[i].z - sites[i].w);
  let estimate = select(secant, dw, abs(dw) > 0.15 * p.targetMass);
  let advance = select(select(0.0, dw, control[5] == -1.0), estimate, control[5] > 0.0);
  // During a source jump the fourth lane holds the local retention
  // factor through the position corrections. The next held step uses
  // the centroid predictor until the weight history has been rebuilt.
  sites[i] = vec4f(b.xy * p.size, sites[i].z + advance, select(sites[i].z, sites[i].w, control[5] <= -2.0));
  state[i] = vec4f(b.zw, old.zw);
}
// At a fixed partition, moving to a cell's ink centroid saves
// (mass / target) * |offset| ^ 2 / spacing ^ 2 in normalized cost.
// Discount this estimate by the fraction of memory lost on the source
// jump. Protect tiny cells and bound the move by one mean spacing.
@compute @workgroup_size(64)
fn recenter(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) {
    return;
  }
  let a = sites[i];
  let mass = max(0.25 * p.targetMass, moments[i].x);
  let offset = moments[i].yz / mass;
  let loss = clamp(1.0 - a.w, 0.0, 1.0);
  let spacing = sqrt(p.size.x * p.size.y / f32(p.n));
  let thermal = p.noise * spacing * inverseSqrt(2.0 * max(1.e-8, 1. - p.decay * p.decay));
  let workPx = loss * (mass / p.targetMass) * dot(offset, offset);
  let live = control[5] == -3.;
  let fraction = min(1.0, workPx / max(0.0002, select(2., 1., live) * thermal * thermal));
  let delta = fraction * offset;
  let step = delta * min(1.0, spacing / max(1e-8, length(delta)));
  let next = clamp(a.xy + step, vec2f(0.), p.size);
  var power = a.z;
  if (live) {
    // Translate the first moment of this partition to the new origin.
    // Subtract the saved squared distance from the weight predictor so
    // a site moving into its ink does not expand again on the next clip.
    let dx = next - a.xy;
    let saving = dot(dx, 2.*offset - dx);
    power -= min(spacing * spacing, saving);
    moments[i] = vec4f(moments[i].x, moments[i].yz - moments[i].x * dx, moments[i].w);
  }
  sites[i] = vec4f(next, power, a.w);
}

@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) {
    return;
  }
  let g = gradient(i);
  state[i] = vec4f(state[i].xy - 0.5 * p.h * g, g);
}

@compute @workgroup_size(64)
fn refresh(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) {
    return;
  }
  state[i] = vec4f(state[i].xy, gradient(i));
  sites[i].w = sites[i].z;
}
// Correct only the final B kick when a force needs further weight iterations.
// There is no particle rollback or trajectory accept/reject operation.
@compute @workgroup_size(64)
fn repair(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n) {
    return;
  }
  let g = gradient(i);
  state[i] = vec4f(state[i].xy + 0.5 * p.h * (state[i].zw - g), g);
}
var<workgroup> merits: array<f32, 64>;
// Backtracking concerns the concave weight dual only. It never accepts or
// rejects positions. Rejected weight trials reuse their direction at half step.
@compute @workgroup_size(64)
fn assess(@builtin(local_invocation_id) id: vec3u) {
  var r2 = 0.0;
  var rmax = 0.0;
  var sum = 0.0;
  for (var i = id.x; i < p.n; i += 64u) {
    let w = sites[i].z - control[4];
    let r = abs((p.targetMass - moments[i].x - p.ridge * w) / p.targetMass);
    r2 += r * r;
    rmax = max(rmax, r);
    sum += p.scale * (moments[i].w + w * (p.targetMass - moments[i].x) - 0.5 * p.ridge * w * w);
  }
  squares[id.x] = r2;
  maxima[id.x] = rmax;
  merits[id.x] = sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride /= 2u) {
    if (id.x < stride) {
      merits[id.x] += merits[id.x + stride];
      squares[id.x] += squares[id.x + stride];
      maxima[id.x] = max(maxima[id.x], maxima[id.x + stride]);
    }
    workgroupBarrier();
  }
  if (id.x == 0u) {
    if (squares[0] <= f32(p.n) * control[6] * control[6] && maxima[0] <= control[7]) {
      work[${offset}u] = 1.0;
      return;
    }
    let reject = control[3] > 0.0 && merits[0] < control[0] - 1e-6 * max(1.0, abs(control[0]));
    control[2] = select(0.0, 1.0, reject);
    if (reject) {
      control[1] *= 0.5;
    } else {
      control[0] = merits[0];
      control[1] = select(1.0, min(1.0, 1.25 * control[1]), control[3] > 0.0);
      control[3] = 1.0;
    }
  }
}

@compute @workgroup_size(64)
fn weights(@builtin(global_invocation_id) id: vec3u) {
  if (work[${offset}u] > 0.0) {
    return;
  }
  let i = id.x;
  if (i >= p.n) {
    return;
  }
  if (control[2] == 0.0) {
    let bound = p.size.x * p.size.y / f32(p.n);
    work[4u * p.n + i] = sites[i].z - control[4];
    work[5u * p.n + i] = clamp(p.weightRate * work[i],-bound, bound);
  }
  sites[i].z = work[4u * p.n + i] + control[1] * work[5u * p.n + i];
}
// Dampen the linear correction only. Increase damping when the weight step
// opposes the remaining residual, then release it as the root approaches.
fn dampedRidge(i: u32) -> f32 {
  let r = (p.targetMass - moments[i].x - p.ridge * (sites[i].z - control[4])) / p.targetMass;
  let base = select(0.55, 0.22, control[5] == -3.) * min(1.0, r * r);
  if (control[5] < 1.5) {
    return p.ridge + base;
  }
  let last = work[2u * p.n + i] - p.ridge;
  let dw = sites[i].z - work[4u * p.n + i];
  let same = dw * r >= 0.0;
  let flag = min(1.0, 4.0 * abs(r));
  let amount = select(min(256.0, 4.0 * last + base), 0.7 * last, same);
  return p.ridge + max(0.1 * base, amount * flag);
}
// Mutual dominant edges form disjoint 2x2 Jacobi blocks. Same ridge-Laplacian
// as the scalar solver; substantially better conditioning for close pairs.
@compute @workgroup_size(64)
fn blockInit(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= p.n || control[2] > 0.0 || work[${offset}u] > 0.0) {
    return;
  }
  let extra = dampedRidge(i);
  var diagonal = extra;
  var strongest = 0.0;
  var partner = -1.0;
  for (var k = 0u; k < 64u; k++) {
    let e = edges[64u * i + k];
    if (e.x < 0.0) {
      break;
    }
    diagonal += e.y;
    if (e.y>strongest) {
      strongest = e.y;
      partner = e.x;
    }
  }
  work[i] = 0.0;
  work[p.n + i] = 0.0;
  work[2u * p.n + i] = extra;
  work[6u * p.n + i] = 0.0;
  work[3u * p.n + i] = select(-1.0, partner, strongest > 0.5 * diagonal);
}

fn blockSolve(i: u32, src: u32, dst: u32) {
  if (i >= p.n || control[2] > 0.0 || work[${offset}u] > 0.0) {
    return;
  }
  var paired = false;
  var j = 0u;
  if (work[3u * p.n + i] >= 0.0) {
    j = u32(work[3u * p.n + i]);
    paired = work[3u * p.n + j] == f32(i);
  }
  var bi = p.targetMass - moments[i].x - p.ridge * (sites[i].z - control[4]);
  var ai = work[2u * p.n + i];
  var ci = 0.0;
  for (var k = 0u; k < 64u; k++) {
    let e = edges[64u * i + k];
    if (e.x < 0.0) {
      break;
    }
    let neighbor = u32(e.x);
    if (paired && neighbor == j) {
      ci = e.y;
    } else {
      ai += e.y;
      bi += e.y * work[src + neighbor];
    }
  }
  var value = bi / ai;
  if (paired) {
    var bj = p.targetMass - moments[j].x - p.ridge * (sites[j].z - control[4]);
    var aj = work[2u * p.n + j];
    var cj = 0.0;
    for (var k = 0u; k < 64u; k++) {
      let e = edges[64u * j + k];
      if (e.x < 0.0) {
        break;
      }
      let neighbor = u32(e.x);
      if (neighbor == i) {
        cj = e.y;
      } else {
        aj += e.y;
        bj += e.y * work[src + neighbor];
      }
    }
    value = ((aj + cj) * bi + ci * bj) / (ai * aj + ai * cj + aj * ci);
  }

  // Chebyshev semi-iteration for the block-preconditioned ridge Laplacian.
  // Symmetric block Jacobi has an upper bound of two. Modes below the
  // window contract more slowly. Check the final residual after backtracking.
  let previous = work[6u * p.n + i];
  var alpha = 1.0 / 1.01850;
  var beta = 0.0;
  var rho = 0.99650 / 1.01850;
  if (previous > 0.0) {
    rho = 1.0 / (2.0 * 1.01850 / 0.99650 - previous);
    alpha = 2.0 * rho / 0.99650;
    beta = rho * previous;
  }
  work[dst + i] = work[src + i] + alpha * (value - work[src + i]) + beta * (work[src + i] - work[dst + i]);
  work[6u * p.n + i] = rho;
}

@compute @workgroup_size(64)
fn blockA(@builtin(global_invocation_id) id: vec3u) {
  blockSolve(id.x, 0u, p.n);
}

@compute @workgroup_size(64)
fn blockB(@builtin(global_invocation_id) id: vec3u) {
  blockSolve(id.x, p.n, 0u);
}

var<workgroup> squares: array<f32, 64>;
var<workgroup> maxima: array<f32, 64>;
`;
}
