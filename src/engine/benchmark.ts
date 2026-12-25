import { findGpu, findModel, findQuant } from '../data/hardware';
import { getCalibrationFingerprint } from './calibrationProfile';
import {
  DEFAULT_TOKEN_BUDGET,
  estimateDecodePassMs,
  estimatePrefillServiceMs,
} from './physics';
import type {
  BenchLevelResult,
  BenchMode,
  BenchSummaryStats,
  BenchmarkReport,
  HardwareConfig,
} from './types';

export interface PredictionComparisonPoint {
  concurrency: number;
  mode: BenchMode;
  offeredQps?: number;
  /** X-axis load value: concurrency for closed-loop, offered QPS for open-loop. */
  load: number;
  measuredTpotMs: number;
  predictedTpotMs: number;
  /** Answer TTFT in v2, first-token TTFT in v1. */
  measuredTtftP50Ms: number;
  /** Predicted answer TTFT when reasoning tokens are reported, otherwise first-token TTFT. */
  predictedTtftP50Ms: number;
  /** Measured TTFT to first generated token (content or reasoning). */
  measuredTtftFirstP50Ms: number;
  /** Predicted TTFT to first generated token. */
  predictedTtftFirstP50Ms: number;
  measuredThroughput: number;
}

export interface CalibrationResult {
  hardware: HardwareConfig;
  previousBwEfficiency: number;
  previousMfu: number;
  tpotRatioBefore: number;
  ttftRatioBefore: number;
  mode: BenchMode;
  fingerprint: string;
}

const SUPPORTED_SCHEMAS = ['kvlens.benchmark/v1', 'kvlens.benchmark/v2'] as const;
const SCHEMA_ERROR_MESSAGE =
  'Unsupported schema: expected "kvlens.benchmark/v1" or "kvlens.benchmark/v2"';

const TTFT_FIXED_OVERHEAD_MS = 10;
const TTFT_BASE_FACTOR = 1.12;
const TTFT_LOAD_FACTOR = 1.45;

const OPEN_LOOP_MAX_BATCH = 256;
const OPEN_LOOP_SOLVER_ITERATIONS = 5;
/** Heuristic scaling of active decode batch with arrival rate and per-pass decode latency. */
const OPEN_LOOP_BATCH_UPDATE_FACTOR = 1.2;
/** Below this utilization, M/M/1 steady-state waiting time applies; above it backlog accumulates. */
const OPEN_LOOP_RHO_CAP = 0.98;
/** TPOT contention stretch saturates smoothly near 0.92 utilization so overload values stay finite. */
const OPEN_LOOP_TPOT_RHO_CAP = 0.92;
const OPEN_LOOP_TPOT_MIN_DENOM = 0.08;
const RATED_BATCH_CANDIDATES = [1, 2, 4, 8, 16, 32, 64, 128, 256];

const SYNTHETIC_CREATED_AT = '2026-01-01T00:00:00.000Z';
const DEFAULT_CONCURRENCY_LEVELS = [1, 4, 8, 16, 32, 64];
const DEFAULT_QPS_LEVELS = [2, 4, 8, 12, 16];
const SYNTHETIC_REQUESTS_PER_LEVEL = 96;

export function getLevelMode(level: BenchLevelResult, report: BenchmarkReport): BenchMode {
  return level.mode ?? report.config?.mode ?? 'closed-loop';
}

export function getLevelFirstTtftStats(level: BenchLevelResult): BenchSummaryStats {
  return level.ttftFirstMs ?? level.ttftMs;
}

function getLevelReasoningMeanTokens(level: BenchLevelResult): number {
  return level.reasoningTokens?.mean ?? 0;
}

function getReportShape(report: BenchmarkReport): {
  inputTokens: number;
  outputTokens: number;
  prefix: number;
} {
  const inputTokens = report.config?.inputTokens ?? 1024;
  const outputTokens = report.config?.outputTokens ?? 256;
  const prefix = Math.max(0, report.config?.sharedPrefixTokens ?? 0);
  return { inputTokens, outputTokens, prefix };
}

function getPrefillWorkload(inputTokens: number, prefix: number): { uncached: number; prefix: number } {
  const safeInput = Math.max(1, inputTokens);
  const safePrefix = Math.min(Math.max(0, prefix), safeInput);
  const cacheRatio = Math.min(0.98, safePrefix / safeInput);
  const uncached = Math.max(16, safeInput * (1 - cacheRatio));
  return { uncached, prefix: safePrefix };
}

function median(values: number[]): number {
  if (values.length === 0) return 1;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function roundTo(v: number, digits = 2): number {
  const m = 10 ** digits;
  return Math.round(v * m) / m;
}

/**
 * Closed-loop prefill + decode prediction for one level.
 *
 * Closed-loop concurrency sweeps bound in-flight requests to C, so open-loop M/M/1
 * 1/(1-rho) queue blow-ups are unphysical (a closed-loop load generator simply waits
 * for a completion before dispatching the next request). Instead, first-token TTFT
 * scales prefill service time (which includes chunked compute, KV traffic, TP alpha-beta
 * AllReduce comm, and pass overhead) by the ratio of batch prefill work to one batch's
 * decode lifetime, plus a small fixed scheduling/client overhead.
 */
function predictClosedLoopLevelStats(
  hw: HardwareConfig,
  tp: number,
  inputTokens: number,
  outputTokens: number,
  prefix: number,
  concurrency: number,
): { tpotMs: number; prefillServiceMs: number; prefillPartMs: number; ttftFirstMs: number } {
  const batch = Math.max(1, concurrency);
  const ctx = Math.max(1, inputTokens + outputTokens * 0.5);
  const tpotMs = estimateDecodePassMs(hw.model, hw.gpu, hw.quant, hw, tp, batch, ctx);
  const { uncached, prefix: safePrefix } = getPrefillWorkload(inputTokens, prefix);
  const prefillServiceMs = estimatePrefillServiceMs(
    hw.model,
    hw.gpu,
    hw.quant,
    hw,
    tp,
    uncached,
    true,
    DEFAULT_TOKEN_BUDGET,
    safePrefix,
  );
  const decodeDurationMs = Math.max(1, outputTokens * tpotMs);
  const batchPrefillWorkRatio = (batch * prefillServiceMs) / decodeDurationMs;
  const prefillPartMs =
    prefillServiceMs * (TTFT_BASE_FACTOR + TTFT_LOAD_FACTOR * batchPrefillWorkRatio);
  return {
    tpotMs,
    prefillServiceMs,
    prefillPartMs,
    ttftFirstMs: prefillPartMs + TTFT_FIXED_OVERHEAD_MS,
  };
}

/**
 * Open-loop first-token TTFT and effective TPOT under Poisson arrivals at rate `qps` (req/s).
 *
 * Service time model (shared with the capacity planner's engine-seconds-per-request concept):
 *  - Prefill service per request: estimatePrefillServiceMs (chunked passes + TP comm).
 *  - Decode service per request: outputTokens * tpotAtRatedBatch / ratedBatch, evaluated at the
 *    throughput-optimal ("rated") decode batch so service time S is an engine/hardware property
 *    rather than collapsing into the circular Little's-law fixed point rho_decode = 1.
 *  - S = prefillServiceMs + decodeEngineMsPerReq, offered utilization rho = lambda * S / 1000.
 *
 * Queue wait Wq:
 *  - Below OPEN_LOOP_RHO_CAP (0.98): M/M/1 mean queue wait Wq = S * rho / (1 - rho)
 *    (applied with rhoCapped = min(rho, OPEN_LOOP_RHO_CAP); no empirical multipliers).
 *  - Above saturation a finite benchmark window cannot reach an infinite steady state: backlog
 *    builds linearly over the run, adding excess-load wait S * max(0, rho - rhoCapped). Keeping
 *    that term makes Wq (and predicted first-token TTFT = prefillServiceMs + Wq + fixed overhead)
 *    finite and strictly increasing with offered QPS even deep into overload.
 *
 * Effective decode batch for per-token latency: 5 fixed-point iterations of decode batch growth
 * with arrival rate, then effective TPOT under engine contention stretches tpotBatch by
 * 1 / (1 - min(rho, OPEN_LOOP_TPOT_RHO_CAP)), clamped below by OPEN_LOOP_TPOT_MIN_DENOM so TPOT
 * rises smoothly near saturation and remains finite (and plottable) when rho >= 1.
 */
function predictOpenLoopLevelStats(
  hw: HardwareConfig,
  tp: number,
  inputTokens: number,
  outputTokens: number,
  prefix: number,
  qps: number,
): {
  prefillServiceMs: number;
  serviceMsPerReq: number;
  tpotBatchMs: number;
  tpotLoadedMs: number;
  ttftFirstMs: number;
  wqMs: number;
  rho: number;
  batchEst: number;
  sustainableQps: number;
} {
  const lambda = Number.isFinite(qps) && qps > 0 ? qps : 0.001;
  const ctx = Math.max(1, inputTokens + outputTokens * 0.5);

  // Rated decode batch maximizes engine token throughput (sequences per ms of forward pass).
  let ratedBatch = 1;
  let tpotAtRatedBatch = estimateDecodePassMs(hw.model, hw.gpu, hw.quant, hw, tp, 1, ctx);
  let bestThroughput = 1 / tpotAtRatedBatch;
  for (const b of RATED_BATCH_CANDIDATES) {
    const passMs = estimateDecodePassMs(hw.model, hw.gpu, hw.quant, hw, tp, b, ctx);
    const throughput = b / passMs;
    if (throughput > bestThroughput) {
      bestThroughput = throughput;
      ratedBatch = b;
      tpotAtRatedBatch = passMs;
    }
  }

  const { uncached, prefix: safePrefix } = getPrefillWorkload(inputTokens, prefix);
  const prefillServiceMs = estimatePrefillServiceMs(
    hw.model,
    hw.gpu,
    hw.quant,
    hw,
    tp,
    uncached,
    true,
    DEFAULT_TOKEN_BUDGET,
    safePrefix,
  );
  const decodeEngineMsPerReq = (outputTokens * tpotAtRatedBatch) / Math.max(1, ratedBatch);
  const serviceMsPerReq = prefillServiceMs + decodeEngineMsPerReq;
  const sustainableQps = serviceMsPerReq > 0 ? 1000 / serviceMsPerReq : 0;

  const rho = (lambda * serviceMsPerReq) / 1000;
  const rhoCapped = Math.min(rho, OPEN_LOOP_RHO_CAP);
  const wqMs =
    (serviceMsPerReq * rhoCapped) / Math.max(0.01, 1 - rhoCapped) +
    Math.max(0, rho - rhoCapped) * serviceMsPerReq;
  const ttftFirstMs = prefillServiceMs + wqMs + TTFT_FIXED_OVERHEAD_MS;

  const initialTpotMs = estimateDecodePassMs(hw.model, hw.gpu, hw.quant, hw, tp, 1, ctx);
  let batchEst = Math.max(
    1,
    Math.min(OPEN_LOOP_MAX_BATCH, Math.round((lambda * initialTpotMs * outputTokens) / 1000)),
  );
  let tpotBatchMs = initialTpotMs;
  for (let i = 0; i < OPEN_LOOP_SOLVER_ITERATIONS; i += 1) {
    tpotBatchMs = estimateDecodePassMs(hw.model, hw.gpu, hw.quant, hw, tp, batchEst, ctx);
    batchEst = Math.max(
      1,
      Math.min(
        OPEN_LOOP_MAX_BATCH,
        Math.round(lambda * tpotBatchMs * OPEN_LOOP_BATCH_UPDATE_FACTOR),
      ),
    );
  }
  tpotBatchMs = estimateDecodePassMs(hw.model, hw.gpu, hw.quant, hw, tp, batchEst, ctx);

  const contentionDenom = Math.max(
    OPEN_LOOP_TPOT_MIN_DENOM,
    1 - Math.min(rho, OPEN_LOOP_TPOT_RHO_CAP),
  );
  const tpotLoadedMs = tpotBatchMs / contentionDenom;

  return {
    prefillServiceMs,
    serviceMsPerReq,
    tpotBatchMs,
    tpotLoadedMs,
    ttftFirstMs,
    wqMs,
    rho,
    batchEst,
    sustainableQps,
  };
}

export function comparePredictionToBenchmark(
  report: BenchmarkReport,
  hw: HardwareConfig,
  tp: number,
): PredictionComparisonPoint[] {
  const { inputTokens, outputTokens, prefix } = getReportShape(report);
  return report.levels.map((level) => {
    const mode = getLevelMode(level, report);
    const reasoningMeanTokens = getLevelReasoningMeanTokens(level);
    const measuredFirstTtft = getLevelFirstTtftStats(level).p50;

    if (mode === 'open-loop') {
      const offeredQps = level.offeredQps ?? level.rps;
      const stats = predictOpenLoopLevelStats(
        hw,
        tp,
        inputTokens,
        outputTokens,
        prefix,
        offeredQps,
      );
      const predictedTtftFirstP50Ms = stats.ttftFirstMs;
      const predictedTtftP50Ms =
        level.ttftFirstMs !== undefined
          ? predictedTtftFirstP50Ms + reasoningMeanTokens * stats.tpotLoadedMs
          : predictedTtftFirstP50Ms;
      return {
        concurrency: level.concurrency,
        mode,
        offeredQps: level.offeredQps,
        load: offeredQps,
        measuredTpotMs: level.tpotMs.p50,
        predictedTpotMs: stats.tpotLoadedMs,
        measuredTtftP50Ms: level.ttftMs.p50,
        predictedTtftP50Ms,
        measuredTtftFirstP50Ms: measuredFirstTtft,
        predictedTtftFirstP50Ms,
        measuredThroughput: level.outputTokensPerSec,
      };
    }

    const closedLoop = predictClosedLoopLevelStats(
      hw,
      tp,
      inputTokens,
      outputTokens,
      prefix,
      level.concurrency,
    );
    // v1 levels report a single TTFT (first token); only add reasoning decode when v2
    // separates ttftFirstMs so v1 closed-loop fit behavior is preserved exactly.
    const predictedTtftFirstP50Ms = closedLoop.ttftFirstMs;
    const predictedTtftP50Ms =
      level.ttftFirstMs !== undefined
        ? predictedTtftFirstP50Ms + reasoningMeanTokens * closedLoop.tpotMs
        : predictedTtftFirstP50Ms;

    return {
      concurrency: level.concurrency,
      mode,
      offeredQps: level.offeredQps,
      load: level.concurrency,
      measuredTpotMs: level.tpotMs.p50,
      predictedTpotMs: closedLoop.tpotMs,
      measuredTtftP50Ms: level.ttftMs.p50,
      predictedTtftP50Ms,
      measuredTtftFirstP50Ms: measuredFirstTtft,
      predictedTtftFirstP50Ms,
      measuredThroughput: level.outputTokensPerSec,
    };
  });
}

export function calibrateHardwareFromBenchmark(
  report: BenchmarkReport,
  hw: HardwareConfig,
  tp: number,
): CalibrationResult {
  const mode: BenchMode =
    report.config?.mode ?? (report.levels.length > 0 ? getLevelMode(report.levels[0], report) : 'closed-loop');
  const fingerprint = getCalibrationFingerprint(hw, tp);

  if (report.levels.length === 0) {
    return {
      hardware: { ...hw },
      previousBwEfficiency: hw.bwEfficiency,
      previousMfu: hw.mfu,
      tpotRatioBefore: 1,
      ttftRatioBefore: 1,
      mode,
      fingerprint,
    };
  }

  const before = comparePredictionToBenchmark(report, hw, tp);
  const tpotRatios = report.levels
    .map((level, i) => {
      if (level.errors >= level.requests || level.tpotMs.p50 <= 0) return null;
      return level.tpotMs.p50 / Math.max(0.1, before[i].predictedTpotMs);
    })
    .filter((r): r is number => r !== null && Number.isFinite(r) && r > 0);

  const tpotRatio = tpotRatios.length > 0 ? median(tpotRatios) : 1;
  const nextBwEfficiency = clamp(hw.bwEfficiency / Math.pow(tpotRatio, 0.85), 0.2, 0.98);

  // MFU calibration uses first-token TTFT (NOT answer TTFT, which embeds reasoning decode time)
  // at the successful level with the lowest offered load, where prefill service dominates queueing.
  const successfulIndices = report.levels
    .map((level, i) => (level.errors < level.requests ? i : -1))
    .filter((i) => i >= 0);
  const candidateIndices = successfulIndices.length > 0 ? successfulIndices : report.levels.map((_, i) => i);
  const lowestIdx = [...candidateIndices].sort((a, b) => {
    const loadA = report.levels[a].offeredQps ?? report.levels[a].concurrency;
    const loadB = report.levels[b].offeredQps ?? report.levels[b].concurrency;
    return loadA - loadB;
  })[0];

  const lowestLevel = report.levels[lowestIdx];
  const measuredFirstP50 = getLevelFirstTtftStats(lowestLevel).p50;
  const predictedFirstP50 = before[lowestIdx].predictedTtftFirstP50Ms;
  // Both measured and predicted first-token TTFT carry the same fixed overhead; strip it so the
  // ratio compares the prefill/queue service part alone. Prefill compute time is inversely
  // proportional to MFU: measured > predicted => ratio < 1 => MFU decreases.
  const measuredComputePart = Math.max(1, measuredFirstP50 - TTFT_FIXED_OVERHEAD_MS);
  const predictedComputePart = Math.max(1, predictedFirstP50 - TTFT_FIXED_OVERHEAD_MS);
  const nextMfu = clamp(hw.mfu * (predictedComputePart / measuredComputePart), 0.05, 0.95);
  const ttftRatio = measuredFirstP50 > 0 && predictedFirstP50 > 0 ? measuredFirstP50 / predictedFirstP50 : 1;

  return {
    hardware: {
      ...hw,
      bwEfficiency: Number(nextBwEfficiency.toFixed(3)),
      mfu: Number(nextMfu.toFixed(3)),
    },
    previousBwEfficiency: hw.bwEfficiency,
    previousMfu: hw.mfu,
    tpotRatioBefore: tpotRatio,
    ttftRatioBefore: ttftRatio,
    mode,
    fingerprint,
  };
}

export function parseBenchmarkReport(raw: unknown): BenchmarkReport {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Invalid benchmark JSON: expected an object');
  }
  const obj = raw as Partial<BenchmarkReport>;
  if (!SUPPORTED_SCHEMAS.includes(obj.schema as (typeof SUPPORTED_SCHEMAS)[number])) {
    throw new Error(SCHEMA_ERROR_MESSAGE);
  }
  if (!Array.isArray(obj.levels) || obj.levels.length === 0) {
    throw new Error('Benchmark report contains no concurrency levels');
  }
  for (const entry of obj.levels as unknown[]) {
    if (!entry || typeof entry !== 'object') {
      throw new Error('Malformed level entry in benchmark report');
    }
    const level = entry as Partial<BenchLevelResult>;
    if (
      typeof level.concurrency !== 'number' ||
      !Number.isFinite(level.concurrency) ||
      !level.ttftMs ||
      typeof level.ttftMs !== 'object' ||
      typeof level.ttftMs.p50 !== 'number' ||
      !Number.isFinite(level.ttftMs.p50) ||
      !level.tpotMs ||
      typeof level.tpotMs !== 'object' ||
      typeof level.tpotMs.p50 !== 'number' ||
      !Number.isFinite(level.tpotMs.p50)
    ) {
      throw new Error('Malformed level entry in benchmark report');
    }
  }
  return obj as BenchmarkReport;
}

function statsWithSpread(p50: number, meanFactor: number, tailFactor: number): BenchSummaryStats {
  return {
    mean: roundTo(p50 * meanFactor),
    p50: roundTo(p50),
    p90: roundTo(p50 * (1 + 0.4 * tailFactor)),
    p95: roundTo(p50 * (1 + 0.7 * tailFactor)),
    p99: roundTo(p50 * (1 + 1.2 * tailFactor)),
    min: roundTo(p50 * 0.72),
    max: roundTo(p50 * (1 + 1.8 * tailFactor)),
  };
}

function tpotDistribution(p50: number): BenchSummaryStats {
  return statsWithSpread(p50, 1.03, 0.7);
}

function itlDistribution(p50: number): BenchSummaryStats {
  return statsWithSpread(p50, 1.04, 0.85);
}

function ttftDistribution(p50: number): BenchSummaryStats {
  return statsWithSpread(p50, 1.12, 1.2);
}

function buildE2eStats(
  firstTtft: BenchSummaryStats,
  tpot: BenchSummaryStats,
  decodeTokens: number,
): BenchSummaryStats {
  // Per-request end-to-end latency = first-token TTFT + decode span over (outputTokens - 1) intervals.
  const sum = (a: number, b: number) => roundTo(a + b * decodeTokens);
  return {
    mean: sum(firstTtft.mean, tpot.mean),
    p50: sum(firstTtft.p50, tpot.p50),
    p90: sum(firstTtft.p90, tpot.p90),
    p95: sum(firstTtft.p95, tpot.p95),
    p99: sum(firstTtft.p99, tpot.p99),
    min: sum(firstTtft.min, tpot.min),
    max: sum(firstTtft.max, tpot.max),
  };
}

/**
 * Deterministic synthetic example for visitors without a GPU: Qwen2.5-32B FP8 on 2x L40S (TP=2)
 * with FP8 KV cache and "true silicon" bwEfficiency 0.61 / mfu 0.34 vs nominal 0.72 / 0.45.
 * Clearly flagged with synthetic: true so it is never mistaken for real measurements.
 */
export function createSyntheticBenchmark(): BenchmarkReport {
  const baseHw: HardwareConfig = {
    model: findModel('qwen2.5-32b'),
    gpu: findGpu('l40s'),
    quant: findQuant('fp8'),
    kvBytes: 1,
    gpuMemoryUtilization: 0.9,
    activationOverheadGiB: 2,
    bwEfficiency: 0.61,
    mfu: 0.34,
    maxModelLen: 16384,
  };

  const inputTokens = 1024;
  const outputTokens = 256;
  const sharedPrefixTokens = 0;
  const tp = 2;
  const concurrencyLevels = [...DEFAULT_CONCURRENCY_LEVELS];

  const levels: BenchLevelResult[] = concurrencyLevels.map((concurrency, idx) => {
    const closed = predictClosedLoopLevelStats(
      baseHw,
      tp,
      inputTokens,
      outputTokens,
      sharedPrefixTokens,
      concurrency,
    );
    const tpotWobble = 1 + Math.sin(idx * 1.7 + 0.4) * 0.05;
    const ttftWobble = 1 + Math.sin(idx * 2.1 + 0.3) * 0.03;
    const tpotP50 = closed.tpotMs * tpotWobble;
    const ttftFirstP50 = closed.ttftFirstMs * ttftWobble;

    const tpotStats = tpotDistribution(tpotP50);
    const itlStats = itlDistribution(tpotP50 * 0.98);
    const firstTtftStats = ttftDistribution(ttftFirstP50);
    const e2eStats = buildE2eStats(firstTtftStats, tpotStats, Math.max(1, outputTokens - 1));
    const e2eMeanMs = e2eStats.mean;

    // Closed-loop Little's law: rps = successes / durationSec ≈ concurrency / meanE2eSec.
    const requests = SYNTHETIC_REQUESTS_PER_LEVEL;
    const errors = idx === 5 ? 2 : 0;
    const successes = requests - errors;
    const durationSec = Math.max(
      0.001,
      roundTo((successes * e2eMeanMs) / (concurrency * 1000), 3),
    );
    const completionTokensTotal = successes * outputTokens;

    return {
      mode: 'closed-loop',
      concurrency,
      requests,
      errors,
      completionTokensTotal,
      durationSec,
      rps: roundTo(successes / durationSec, 3),
      outputTokensPerSec: roundTo(completionTokensTotal / durationSec, 1),
      ttftFirstMs: { ...firstTtftStats },
      ttftMs: { ...firstTtftStats },
      tpotMs: tpotStats,
      itlMs: itlStats,
      e2eMs: e2eStats,
    };
  });

  const report: BenchmarkReport = {
    schema: 'kvlens.benchmark/v2',
    createdAt: SYNTHETIC_CREATED_AT,
    endpoint: 'http://127.0.0.1:8000/v1',
    model: 'Qwen2.5-32B-Instruct-FP8',
    hardwareNote: 'Synthetic example on 2x L40S topology; not real measurements.',
    synthetic: true,
    config: {
      mode: 'closed-loop',
      concurrencyLevels,
      qpsLevels: [],
      requestsPerLevel: SYNTHETIC_REQUESTS_PER_LEVEL,
      inputTokens,
      outputTokens,
      sharedPrefixTokens,
      temperature: 0,
    },
    levels,
  };
  return parseBenchmarkReport(report);
}

/**
 * General-purpose deterministic synthetic benchmark generator for arbitrary topologies
 * (dense/MoE/MLA models, FP8/BF16 KV cache, closed-loop concurrency or open-loop QPS sweeps).
 * Measured values come from the shared physics model at the supplied "true silicon" bw/mfu
 * with small deterministic wobble, and throughput/timing fields satisfy Little's law and
 * duration/rps consistency. Always sets synthetic: true and schema kvlens.benchmark/v2.
 */
export function generateSyntheticBenchmark(options: {
  modelId?: string;
  gpuId?: string;
  quantId?: string;
  kvBytes?: number;
  tp: number;
  bwEfficiency?: number;
  mfu?: number;
  mode: BenchMode;
  concurrencyLevels?: number[];
  qpsLevels?: number[];
  inputTokens?: number;
  outputTokens?: number;
  sharedPrefixTokens?: number;
  hardwareNote?: string;
  modelLabel?: string;
}): BenchmarkReport {
  const model = findModel(options.modelId ?? 'qwen2.5-32b');
  const gpu = findGpu(options.gpuId ?? 'l40s');
  const quant = findQuant(options.quantId ?? 'fp8');
  const tp = Math.max(1, Math.round(options.tp));
  const inputTokens = Math.max(16, Math.round(options.inputTokens ?? 1024));
  const outputTokens = Math.max(1, Math.round(options.outputTokens ?? 256));
  const prefix = Math.max(0, Math.round(options.sharedPrefixTokens ?? 0));

  const trueHw: HardwareConfig = {
    model,
    gpu,
    quant,
    kvBytes: options.kvBytes ?? (quant.id === 'fp8' ? 1 : 2),
    gpuMemoryUtilization: 0.9,
    activationOverheadGiB: 2,
    bwEfficiency: options.bwEfficiency ?? 0.61,
    mfu: options.mfu ?? 0.34,
    maxModelLen: Math.min(16384, model.maxContext),
  };

  const mode = options.mode;
  const concurrencyLevels =
    mode === 'closed-loop'
      ? [...(options.concurrencyLevels ?? DEFAULT_CONCURRENCY_LEVELS)]
      : [];
  const qpsLevels =
    mode === 'open-loop' ? [...(options.qpsLevels ?? DEFAULT_QPS_LEVELS)] : [];
  const requests = SYNTHETIC_REQUESTS_PER_LEVEL;
  const decodeTokens = Math.max(1, outputTokens - 1);

  let levels: BenchLevelResult[];
  if (mode === 'open-loop') {
    levels = qpsLevels.map((qps, idx) => {
      const stats = predictOpenLoopLevelStats(
        trueHw,
        tp,
        inputTokens,
        outputTokens,
        prefix,
        qps,
      );
      const ttftWobble = 1 + Math.sin(idx * 1.3 + 0.5) * 0.03;
      const tpotWobble = 1 + Math.sin(idx * 1.7 + 0.4) * 0.03;
      const ttftFirstP50 = stats.ttftFirstMs * ttftWobble;
      const tpotP50 = stats.tpotLoadedMs * tpotWobble;

      const firstTtftStats = ttftDistribution(ttftFirstP50);
      const tpotStats = tpotDistribution(tpotP50);
      const itlStats = itlDistribution(tpotP50);
      const e2eStats = buildE2eStats(firstTtftStats, tpotStats, decodeTokens);

      // In a finite open-loop run, achieved completion throughput saturates at server capacity
      // when offered load exceeds it. durationSec = requests / rps keeps rps, durationSec,
      // and outputTokensPerSec internally consistent.
      const rpsCeiling = Math.min(qps, stats.sustainableQps * (0.98 + Math.sin(idx * 2.3) * 0.01));
      const rpsTarget = Math.max(1e-3, rpsCeiling);
      const errors = 0;
      const successes = requests - errors;
      const durationSec = Math.max(0.001, roundTo(requests / rpsTarget, 3));
      const completionTokensTotal = successes * outputTokens;

      // Peak in-flight from Little's law on observed completion latency, bounded by total requests
      // dispatched in the finite benchmark window.
      const concurrency = Math.max(
        1,
        Math.min(requests, Math.round((qps * e2eStats.mean) / 1000)),
      );

      return {
        mode: 'open-loop',
        concurrency,
        offeredQps: qps,
        requests,
        errors,
        completionTokensTotal,
        durationSec,
        rps: roundTo(successes / durationSec, 3),
        outputTokensPerSec: roundTo(completionTokensTotal / durationSec, 1),
        ttftFirstMs: { ...firstTtftStats },
        ttftMs: { ...firstTtftStats },
        tpotMs: tpotStats,
        itlMs: itlStats,
        e2eMs: e2eStats,
      };
    });
  } else {
    levels = concurrencyLevels.map((concurrency, idx) => {
      const closed = predictClosedLoopLevelStats(
        trueHw,
        tp,
        inputTokens,
        outputTokens,
        prefix,
        concurrency,
      );
      const tpotWobble = 1 + Math.sin(idx * 1.7 + 0.4) * 0.05;
      const ttftWobble = 1 + Math.sin(idx * 2.1 + 0.3) * 0.03;
      const tpotP50 = closed.tpotMs * tpotWobble;
      const ttftFirstP50 = closed.ttftFirstMs * ttftWobble;

      const tpotStats = tpotDistribution(tpotP50);
      const itlStats = itlDistribution(tpotP50 * 0.98);
      const firstTtftStats = ttftDistribution(ttftFirstP50);
      const e2eStats = buildE2eStats(firstTtftStats, tpotStats, decodeTokens);
      const e2eMeanMs = e2eStats.mean;

      const errors = 0;
      const successes = requests - errors;
      // Closed-loop Little's law: mean in-flight = concurrency => rps ≈ concurrency / e2eSec.
      const durationSec = Math.max(
        0.001,
        roundTo((successes * e2eMeanMs) / (Math.max(1, concurrency) * 1000), 3),
      );
      const completionTokensTotal = successes * outputTokens;

      return {
        mode: 'closed-loop',
        concurrency,
        requests,
        errors,
        completionTokensTotal,
        durationSec,
        rps: roundTo(successes / durationSec, 3),
        outputTokensPerSec: roundTo(completionTokensTotal / durationSec, 1),
        ttftFirstMs: { ...firstTtftStats },
        ttftMs: { ...firstTtftStats },
        tpotMs: tpotStats,
        itlMs: itlStats,
        e2eMs: e2eStats,
      };
    });
  }

  const hardwareNote =
    options.hardwareNote ??
    `Synthetic example (${model.id} on ${tp}x ${gpu.id}, TP=${tp}); generated from physics model, not real GPU measurements.`;

  return {
    schema: 'kvlens.benchmark/v2',
    createdAt: SYNTHETIC_CREATED_AT,
    endpoint: 'http://127.0.0.1:8000/v1',
    model: options.modelLabel ?? model.label,
    hardwareNote,
    synthetic: true,
    config: {
      mode,
      concurrencyLevels,
      qpsLevels,
      requestsPerLevel: requests,
      inputTokens,
      outputTokens,
      sharedPrefixTokens: prefix,
      temperature: 0,
    },
    levels,
  };
}
