import { IdentityTable } from '../geometry/identity.js';
import { localMemory } from './local-bath.js';
import { SpacetimeStippler } from './spacetime-transport.js';
import { AnalyticGPU } from '../geometry/gpu-transport.js';
import { AdaptiveBAOAB } from './baoab.js';
import {
  baoabParameters,
  inkCoverage,
  overlapBath,
  populationTarget,
  transferMomenta,
} from './baoab-state.js';
import { PilotGrid, ConfigurationEscort } from './ensemble-escort.js';
import { LocalExchange } from './ensemble-population.js';

function level(width, height, budget) {
  const grid = new PilotGrid(width, height, budget);
  return {
    grid,
    escort: new ConfigurationEscort(grid),
    exchange: new LocalExchange(grid),
    before: null,
    spare: null,
  };
}
function readSource(level, engine, temperature) {
  const next = level.grid.read(engine, temperature, level.spare, level.before);
  level.spare = level.before;
  level.before = next;
}

// Coordinate escort and unbalanced population exchange precede the usual
// drift/thermostat. Persistent momenta live in the original Cartesian frame.
// No fine-cell readback is required to decide the source update.
export class EscortedBAOAB extends AdaptiveBAOAB {
  constructor(engine, gpu) {
    super(engine, gpu);
    this.liveTransport = true;
    this.local = level(engine.width, engine.height, engine.count);
    this.small = engine.count < 16 ? this.local : level(engine.width, engine.height, 2);
  }
  thermalSettings(settings, changed, held) {
    const e = this.engine;
    if (changed || !this.ready) {
      let squares = 0;
      for (let i = 0; i < e.density.length; i++) squares += e.density[i] ** 2;
      this.coverage = inkCoverage(e.totalMass, squares, e.density.length);
    }
    const heat = settings.mixing?.temperature ?? 0.003;
    let friction = settings.mixing?.friction ?? 0.12;
    // Zero selects Settle in the studio. Count ordinary steps from the start
    // of a hold, so the return to Balanced never depends on the dot pattern.
    if (!held || friction !== 0 || heat !== this.lastHeat) this.settleStart = undefined;
    this.lastHeat = heat;
    if (friction === 0) {
      if (held) this.settleStart ??= this.step;
      friction = held && this.step - this.settleStart < 800 ? 0.03 : 0.12;
    }
    return {
      ...settings,
      mixing: { ...settings.mixing, friction, temperature: heat * this.coverage },
    };
  }
  configureBath(previousMass, substeps) {
    const e = this.engine;
    const changed = this.ready && e.densityChange > 0;
    if (changed) {
      // Restart the dual at ordinary Voronoi cells after external transport.
      e.powers.fill(0, 0, e.activeCount);
      overlapBath(this.parameters, previousMass, e.totalMass, e.densityChange, substeps);
    }
    if (changed || !this.ready) this.hasWeightHistory = false;
    this.forceRounds = changed ? 4 : 2;
    this.linearSweeps = changed ? 20 : 24;
  }
  rememberSource(settings) {
    if (!this.engine.densityChange || !this.engine.activeCount) this.history = null;
    const e = this.engine,
      temperature = settings.mixing?.temperature ?? 0.003;
    if (!e.activeCount) {
      this.previousDensity = null;
      for (const l of [this.local, this.small]) {
        l.before = null;
        l.exchange.carry.fill(0);
      }
      return;
    }
    this.previousDensity ??= e.density.slice();
    if (!this.local.before) readSource(this.local, e, temperature);
    if (e.activeCount <= 2 && !this.small.before) readSource(this.small, e, temperature);
  }
  advanceSource(desired, settings) {
    const e = this.engine,
      temperature = settings.mixing?.temperature ?? 0.003;
    const l = e.activeCount <= 2 && desired <= 2 ? this.small : this.local;
    const previous = l.before;
    readSource(l, e, temperature);
    l.escort.prepare(previous, l.before, e.activeCount, desired);
    Object.assign(
      this.work,
      l.exchange.apply(
        e,
        l.escort,
        previous,
        l.before,
        desired,
        temperature,
        this.normal,
        this.previousDensity
      )
    );
    this.memoryBuffer ??= new Float32Array(e.count);
    this.sourceMemory = localMemory(l.grid, previous, l.before, e, this.memoryBuffer);
    if (this.liveTransport && e.activeCount > 2 && (this.substeps ?? 1) === 1) {
      this.predictMotion();
    } else this.history = null;
    this.previousDensity.set(e.density);
    if (l !== this.local) readSource(this.local, e, temperature);
    if (l !== this.small && this.small !== this.local) {
      if (desired <= 2) readSource(this.small, e, temperature);
      else this.small.before = null;
    }
  }

  // Correct only the difference between two predictions of the same move.
  // A retained ID remembers its previous *actual* displacement. Births have
  // no history, and holding an image clears it. Keep thermal momenta separate.
  predictMotion() {
    const { points, ids, activeCount: n, width, height } = this.engine;
    const slots = (this.lookup ??= new IdentityTable());
    slots.build(this.ids, this.ids.length);
    this.sourceSlots = slots;
    // Limit the predictor to an eighth of the finest nominal spacing.
    const limit = Math.min(0.25, Math.sqrt((width * height) / this.engine.count) / 8);
    const next = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) {
      const j = slots.get(ids[i]);
      const x = j < 0 ? points[2 * i] : this.sites[4 * j];
      const y = j < 0 ? points[2 * i + 1] : this.sites[4 * j + 1];
      next[2 * i] = x;
      next[2 * i + 1] = y;
      if (j < 0 || !this.history) continue;
      const dx = 2 * x - this.history[2 * j] - points[2 * i];
      const dy = 2 * y - this.history[2 * j + 1] - points[2 * i + 1];
      const drive = Math.min(1, 3 * Math.sqrt(1 - this.sourceMemory[i]));
      const blend = 0.9 * drive * Math.min(1, limit / Math.sqrt(dx * dx + dy * dy + 1e-9));
      points[2 * i] = Math.max(0, Math.min(width, points[2 * i] + blend * dx));
      points[2 * i + 1] = Math.max(0, Math.min(height, points[2 * i + 1] + blend * dy));
    }
    this.history = next;
  }

  static async create(engine) {
    const gpu = await AnalyticGPU.create(engine.width, engine.height, engine.count);
    const s = new this(engine, gpu);
    try {
      await s.initialize();
      return s;
    } catch (error) {
      gpu.destroy();
      throw error;
    }
  }
  async force(kind) {
    const g = this.gpu;
    g.inForce = true;
    this.completedGeometry = 0;
    g.device.queue.writeBuffer(g.work, g.forceStopOffset * 4, Float32Array.of(0, 0, 0));
    try {
      return await super.force(kind);
    } finally {
      g.inForce = false;
    }
  }
  // Only uninterrupted studio holds use the two-step cadence and Settle.
  heldSampling(settings, sourceChanged) {
    return (
      this.liveTransport &&
      settings.frozen &&
      this.ready &&
      !sourceChanged &&
      !this.driven &&
      this.forceValid &&
      this.substeps == null &&
      settings.mixing?.stepFactor == null
    );
  }
  async process(gray, settings = {}) {
    const started = performance.now(),
      e = this.engine,
      g = this.gpu,
      wasReady = this.ready;
    this.work = {
      submissions: 0,
      geometryPasses: 0,
      reusedForceGeometry: 0,
      forceRepairs: 0,
      extraForceBatches: 0,
      baoabSteps: 0,
      sourceExchangeMs: 0,
    };
    const previousMass = e.totalMass;
    const previousIds = this.ids,
      previousState = this.state;
    if (
      !e.prepare(gray, { ...settings, mode: 'lloyd', resetOnCut: false, managePopulation: false })
    ) {
      this.ids = new Uint32Array();
      this.state = new Float32Array();
      this.ready = false;
      this.forceValid = false;
      this.rememberSource(settings);
      e.metrics = {
        phase: 'mixing',
        analytic: true,
        capacityRms: 0,
        births: 0,
        deaths: previousIds.length,
        mixing: {
          model: 'dynamic-potential',
          empty: true,
          simulationTime: this.simulationTime,
          ...this.work,
        },
      };
      return new Float32Array();
    }
    // Build an initial condition before assigning the first momenta. This
    // runs only when no prior particles exist, never on live source changes.
    if (!wasReady && !previousIds.length) {
      const initializer = new SpacetimeStippler(e, g);
      for (let i = 0; i < 8; i++)
        await initializer.process(gray, {
          ...settings,
          cycles: 2,
          resetOnCut: false,
          frozen: false,
        });
    }
    const sourceChanged = e.densityChange !== 0,
      desired = populationTarget(e.totalMass, e.width * e.height, e.count);
    const held = this.heldSampling(settings, sourceChanged);
    settings = this.thermalSettings(settings, sourceChanged, held);
    if (wasReady && sourceChanged) {
      const start = performance.now();
      this.advanceSource(desired, settings);
      this.work.sourceExchangeMs = performance.now() - start;
    }
    const n = e.activeCount,
      ids = e.ids.subarray(0, n),
      changed = ids.length !== previousIds.length || ids.some((id, i) => id !== previousIds[i]);
    const substeps = this.substeps ?? 1;
    if (!Number.isInteger(substeps) || substeps < 1 || substeps > 8)
      throw Error('Invalid BAOAB substeps');
    this.parameters = baoabParameters(e.width, e.height, n, e.totalMass, {
      ...settings.mixing,
      stepFactor: (settings.mixing?.stepFactor ?? 0.35) / substeps,
    });
    this.configureBath(previousMass, substeps);
    let births = 0,
      deaths = 0;
    if (changed) {
      const transfer = transferMomenta(
        previousIds,
        previousState,
        ids,
        this.parameters.temperature,
        this.normal,
        { retainForces: true, slots: this.sourceSlots }
      );
      this.state = transfer.state;
      births = transfer.births;
      deaths = transfer.deaths;
      this.ids = ids.slice();
      g.device.queue.writeBuffer(this.dynamics, 0, this.state);
      g.device.queue.writeBuffer(this.identities, 0, this.ids);
    }
    this.sourceSlots = undefined;
    // The driven map leaves a force for its own frozen partition. On
    // returning to ordinary dynamics, solve at the endpoint before B/2.
    const refresh = !wasReady || !this.forceValid || (this.driven && !sourceChanged);
    this.driven = false;
    this.work.forceRefreshed = refresh;
    g.setCount(n);
    if (refresh || changed || sourceChanged)
      g.upload(e.points, e.powers, e.density, this.sourceMemory);
    if (refresh) await this.force('refresh');
    // Survivors keep the old force for the opening kick. Newborns enter
    // with Maxwell momenta and zero old force. After drift and a thermostat
    // step, live images get a position correction before the closing kick.
    // For a held print the studio can show every second sample. Advance the
    // same kernel twice, including both force checks and independent draws.
    // A fixed stride avoids selecting samples by how fast a state converges.
    const steps = held && !changed && !refresh ? 2 : substeps;
    for (let k = 0; k < steps; k++) {
      await this.force('step');
      this.work.baoabSteps++;
      this.step++;
      this.simulationTime += this.parameters.h;
    }
    this.ready = true;
    this.forceValid = true;
    const dots = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      e.points[2 * i] = this.sites[4 * i];
      e.points[2 * i + 1] = this.sites[4 * i + 1];
      e.powers[i] = this.sites[4 * i + 2];
      e.mass[i] = this.moments[4 * i];
      dots[3 * i] = e.points[2 * i] / e.width;
      dots[3 * i + 1] = e.points[2 * i + 1] / e.height;
      dots[3 * i + 2] = e.fixedRadius / e.width;
    }
    this.rememberSource(settings);
    e.frame++;
    e.metrics = {
      phase: 'mixing',
      analytic: !this.driven,
      capacityRms: this.diagnostics.capacityRms,
      births,
      deaths,
      mixing: {
        model: 'dynamic-potential',
        ...this.diagnostics,
        ...this.work,
        sourceChanged,
        targetCount: desired,
        temperature: this.parameters.temperature,
        friction: settings.mixing?.friction ?? 0.03,
        coverage: this.coverage ?? 1,
        decay: this.parameters.decay,
        stepSize: this.parameters.h,
        simulationTime: this.simulationTime,
        stepMs: performance.now() - started,
        adjusted: false,
      },
    };
    return dots;
  }
}
