import { IdentityTable } from '../geometry/identity.js';

// Ink determines the number of dots. Every dot keeps the same radius.
export function populationTarget(totalMass, area, budget) {
  return totalMass < 1e-7
    ? 0
    : Math.max(1, Math.min(budget, Math.round((budget * totalMass) / area)));
}

// Called only on a population change. Slots are storage, IDs are particles.
// Retained momenta are copied bit-for-bit; births receive independent Maxwell
// velocities. An endpoint source jump retains old forces for the opening kick;
// ordinary refits discard them and rebuild at the new coordinates.
export function transferMomenta(
  oldIds,
  oldState,
  ids,
  theta,
  normal,
  { retainForces = false, slots } = {}
) {
  if (!slots) {
    slots = new IdentityTable();
    slots.build(oldIds, oldIds.length);
  }
  const state = new Float32Array(ids.length * 4);
  let births = 0;
  for (let i = 0; i < ids.length; i++) {
    const old = slots.get(ids[i]);
    if (old < 0) {
      state[4 * i] = Math.sqrt(theta) * normal();
      state[4 * i + 1] = Math.sqrt(theta) * normal();
      births++;
    } else {
      state[4 * i] = oldState[4 * old];
      state[4 * i + 1] = oldState[4 * old + 1];
      if (retainForces) {
        state[4 * i + 2] = oldState[4 * old + 2];
        state[4 * i + 3] = oldState[4 * old + 3];
      }
    }
  }
  return { state, births, deaths: oldIds.length - ids.length + births };
}

export function baoabParameters(
  width,
  height,
  count,
  totalMass,
  { temperature = 0.003, friction = 0.03, stepFactor = 0.35 } = {}
) {
  if (
    ![width, height, count, totalMass, stepFactor].every((x) => Number.isFinite(x) && x > 0) ||
    !Number.isInteger(count) ||
    !Number.isFinite(temperature) ||
    temperature < 0 ||
    temperature > 0.0075 ||
    !Number.isFinite(friction) ||
    friction < 0.001 ||
    friction > 1
  )
    throw Error('Invalid mixing parameters');
  const h = stepFactor / Math.sqrt(count),
    gamma = friction * Math.sqrt(count);
  return {
    h,
    gamma,
    temperature,
    decay: Math.exp(-gamma * h),
    noise: Math.sqrt(-temperature * Math.expm1(-2 * gamma * h)),
    target: totalMass / count,
    kappa: (4 * width * height) / count,
    scale: (count * count) / (totalMass * width * height),
  };
}

// A dot typically sees density sum(rho^2)/sum(rho). Divide mean density
// by that value to express the temperature knob in local spacing units.
export function inkCoverage(mass, squares, pixels) {
  return squares > 0 ? Math.min(1, (mass * mass) / (pixels * squares)) : 0;
}

// The overlap depends exclusively on the two images. The combined OU step
// preserves the new Maxwell distribution for any prescribed overlap.
export function overlapBath(p, before, after, change, substeps = 1) {
  if (!change || !before) return;
  const shared = Math.min(
    1,
    Math.max(0, (before + after - change) / (2 * Math.max(before, after)))
  );
  p.decay *= shared ** (1 / substeps);
  p.noise = Math.sqrt(p.temperature * (1 - p.decay * p.decay));
}
