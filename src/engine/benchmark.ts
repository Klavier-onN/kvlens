import type { BenchmarkReport, HardwareConfig } from './types';
import {
  getFlopsPerPrefillToken,
  getWeightsTotalBytes,
  bytesToGiB,
} from './memory';
import {
  estimateDecodeStepMs,
  getEffectivePrefillFlopsPerSec,
} from './planner';

export interface PredictionComparisonPoint {
  concurrency: number;
  measuredTpotMs: number;
  predictedTpotMs: number;
  measuredTtftP50Ms: number;
  predictedTtftP50Ms: number;
  measuredThroughput: number;
}

export interface CalibrationResult {
  hardware: HardwareConfig;
  previousBwEfficiency: number;
  previousMfu: number;
  tpotRatioBefore: number;
  ttftRatioBefore: number;
}

function median(values: number[]): number {
  if (values.length === 0) return 1;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

const TTFT_FIXED_OVERHEAD_MS = 10;
const TTFT_BASE_FACTOR = 1.12;
const TTFT_LOAD_FACTOR = 1.45;

function estimateLevelEngineDemandMs(
  report: BenchmarkReport,
  hw: HardwareConfig,
  tp: number,
  concurrency: number,
): { prefillComputeMs: number; tpotMs: number } {
  const ctx = report.config.inputTokens + report.config.outputTokens * 0.5;
  const tpotMs = estimateDecodeStepMs(
    hw.model,
    hw.gpu,
    hw.quant,
    hw,
    tp,
    concurrency,
    ctx,
  );
  const prefix = report.config.sharedPrefixTokens ?? 0;
  const cacheRatio = Math.min(0.98, prefix / Math.max(1, report.config.inputTokens)) * 0.95;
  const uncached = Math.max(16, report.config.inputTokens * (1 - cacheRatio));
  const effFlops = getEffectivePrefillFlopsPerSec(hw.model, hw.gpu, hw.quant, hw, tp);
  const prefillComputeMs =
    ((uncached * getFlopsPerPrefillToken(hw.model, uncached)) / effFlops) * 1000;
  return { prefillComputeMs, tpotMs };
}

/**
 * Closed-loop concurrency sweeps bound in-flight requests to C, so open-loop M/M/1
 * 1/(1-rho) blow-ups are unphysical. Instead, TTFT scales with prefill compute time
 * and the ratio of batch prefill work to a batch's decode lifetime.
 */
function estimateLevelTtftParts(
  report: BenchmarkReport,
  hw: HardwareConfig,
  tp: number,
  concurrency: number,
): { computePartMs: number; fixedPartMs: number; tpotMs: number } {
  const { prefillComputeMs, tpotMs } = estimateLevelEngineDemandMs(report, hw, tp, concurrency);
  const decodeDurationMs = Math.max(1, report.config.outputTokens * tpotMs);
  const batchPrefillWorkRatio = (concurrency * prefillComputeMs) / decodeDurationMs;
  const computePartMs =
    prefillComputeMs * (TTFT_BASE_FACTOR + TTFT_LOAD_FACTOR * batchPrefillWorkRatio);
  return { computePartMs, fixedPartMs: TTFT_FIXED_OVERHEAD_MS, tpotMs };
}

export function comparePredictionToBenchmark(
  report: BenchmarkReport,
  hw: HardwareConfig,
  tp: number,
): PredictionComparisonPoint[] {
  return report.levels.map((level) => {
    const { computePartMs, fixedPartMs, tpotMs } = estimateLevelTtftParts(
      report,
      hw,
      tp,
      level.concurrency,
    );
    return {
      concurrency: level.concurrency,
      measuredTpotMs: level.tpotMs.p50,
      predictedTpotMs: tpotMs,
      measuredTtftP50Ms: level.ttftMs.p50,
      predictedTtftP50Ms: computePartMs + fixedPartMs,
      measuredThroughput: level.outputTokensPerSec,
    };
  });
}

export function calibrateHardwareFromBenchmark(
  report: BenchmarkReport,
  hw: HardwareConfig,
  tp: number,
): CalibrationResult {
  if (report.levels.length === 0) {
    return {
      hardware: hw,
      previousBwEfficiency: hw.bwEfficiency,
      previousMfu: hw.mfu,
      tpotRatioBefore: 1,
      ttftRatioBefore: 1,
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

  // Use lowest concurrency point with successful requests for compute (MFU) calibration.
  const lowest = report.levels.find((l) => l.errors < l.requests) ?? report.levels[0];
  const lowestParts = estimateLevelTtftParts(report, hw, tp, lowest.concurrency);
  const measuredComputePart = Math.max(1, lowest.ttftMs.p50 - lowestParts.fixedPartMs);
  const ttftRatio = lowest.ttftMs.p50 > 0 ? lowest.ttftMs.p50 / (lowestParts.computePartMs + lowestParts.fixedPartMs) : 1;
  // Prefill compute time is inversely proportional to MFU, so invert linearly.
  const nextMfu = clamp(hw.mfu * (lowestParts.computePartMs / measuredComputePart), 0.05, 0.95);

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
  };
}

export function parseBenchmarkReport(raw: unknown): BenchmarkReport {
  if (!raw || typeof raw !== 'object') {
    throw new Error('Invalid benchmark JSON: expected an object');
  }
  const obj = raw as Partial<BenchmarkReport>;
  if (obj.schema !== 'kvlens.benchmark/v1') {
    throw new Error('Unsupported schema: expected "kvlens.benchmark/v1"');
  }
  if (!Array.isArray(obj.levels) || obj.levels.length === 0) {
    throw new Error('Benchmark report contains no concurrency levels');
  }
  for (const level of obj.levels) {
    if (
      typeof level.concurrency !== 'number' ||
      !level.ttftMs ||
      !level.tpotMs ||
      typeof level.ttftMs.p50 !== 'number' ||
      typeof level.tpotMs.p50 !== 'number'
    ) {
      throw new Error('Malformed level entry in benchmark report');
    }
  }
  return obj as BenchmarkReport;
}

/**
 * Deterministic synthetic example for visitors without a GPU.
 * Clearly flagged with synthetic: true so it is never mistaken for real measurements.
 */
export function createSyntheticBenchmark(): BenchmarkReport {
  // Model a Qwen2.5-32B FP8 deployment on 2x L40S with realistic kernel/scheduling inefficiency.
  const baseHw: HardwareConfig = {
    model: {
      id: 'qwen2.5-32b',
      label: 'Qwen2.5-32B-Instruct',
      hfRepo: 'Qwen/Qwen2.5-32B-Instruct',
      paramsB: 32.5,
      activeParamsB: 32.5,
      isMoe: false,
      nativeFp8: false,
      architecture: 'gqa',
      layers: 64,
      hiddenSize: 5120,
      attnHeads: 40,
      kvHeads: 8,
      headDim: 128,
      maxContext: 131072,
      sourceUrl: '',
    },
    gpu: {
      id: 'l40s',
      label: 'L40S · 48 GB',
      vendor: 'NVIDIA',
      memoryGB: 48,
      bandwidthGBs: 864,
      bf16Tflops: 362,
      supportsFp8: true,
      nvlink: false,
      interconnectGBs: 32,
      maxPerNode: 8,
    },
    quant: {
      id: 'fp8',
      label: 'FP8 (W8A8)',
      weightBytesPerParam: 1.04,
      computeRateMultiplier: 1.85,
      requiresFp8TensorCore: true,
    },
    kvBytes: 1,
    gpuMemoryUtilization: 0.9,
    activationOverheadGiB: 2,
    // Synthetic "silicon" deviates from nominal roofline assumptions.
    bwEfficiency: 0.61,
    mfu: 0.34,
    maxModelLen: 16384,
  };
  void bytesToGiB(getWeightsTotalBytes(baseHw.model, baseHw.quant));

  const levels = [1, 4, 8, 16, 32, 64].map((concurrency, idx) => {
    const tpot = estimateDecodeStepMs(
      baseHw.model,
      baseHw.gpu,
      baseHw.quant,
      baseHw,
      2,
      concurrency,
      1024 + 256,
    );
    const wobble = 1 + Math.sin(idx * 1.7 + 0.4) * 0.05;
    const tpotP50 = tpot * wobble;
    const prefill = estimateLevelEngineDemandMs(
      {
        schema: 'kvlens.benchmark/v1',
        createdAt: '',
        endpoint: '',
        model: '',
        config: {
          concurrencyLevels: [1, 4, 8, 16, 32, 64],
          requestsPerLevel: 64,
          inputTokens: 1024,
          outputTokens: 256,
          sharedPrefixTokens: 0,
          temperature: 0,
        },
        levels: [],
      },
      baseHw,
      2,
      concurrency,
    );
    const ttftP50 =
      (prefill.prefillComputeMs + TTFT_FIXED_OVERHEAD_MS) *
      (1.15 + (concurrency / 64) * 1.9) *
      (1 + Math.cos(idx) * 0.03);
    const itlMean = tpotP50 * 1.04;
    const tpotStats = {
      mean: round2(tpotP50 * 1.03),
      p50: round2(tpotP50),
      p90: round2(tpotP50 * 1.28),
      p95: round2(tpotP50 * 1.45),
      p99: round2(tpotP50 * 1.85),
      min: round2(tpotP50 * 0.82),
      max: round2(tpotP50 * 2.4),
    };
    const itlStats = {
      mean: round2(itlMean),
      p50: round2(tpotP50 * 0.98),
      p90: round2(itlMean * 1.35),
      p95: round2(itlMean * 1.6),
      p99: round2(itlMean * 2.3),
      min: round2(tpotP50 * 0.7),
      max: round2(itlMean * 3.8),
    };
    const ttftStats = {
      mean: round2(ttftP50 * 1.12),
      p50: round2(ttftP50),
      p90: round2(ttftP50 * 1.48),
      p95: round2(ttftP50 * 1.78),
      p99: round2(ttftP50 * 2.3),
      min: round2(ttftP50 * 0.72),
      max: round2(ttftP50 * 3.1),
    };
    const e2eMean = ttftStats.mean + itlMean * 255;
    const e2eMs = {
      mean: round2(e2eMean),
      p50: round2(ttftP50 + tpotP50 * 255),
      p90: round2(ttftP50 * 1.4 + tpotP50 * 1.3 * 255),
      p95: round2(ttftP50 * 1.6 + tpotP50 * 1.4 * 255),
      p99: round2(ttftP50 * 2 + tpotP50 * 1.6 * 255),
      min: round2(ttftP50 * 0.8 + tpotP50 * 0.8 * 255),
      max: round2(e2eMean * 2.2),
    };
    const requests = 96;
    const errors = idx === 5 ? 2 : 0;
    const successes = requests - errors;
    const durationSec = round2((successes * e2eMean) / (concurrency * 1000) * 1.08);
    const completionTokensTotal = successes * 256;
    return {
      concurrency,
      requests,
      errors,
      completionTokensTotal,
      durationSec,
      rps: round2(successes / durationSec, 3),
      outputTokensPerSec: round2(completionTokensTotal / durationSec, 1),
      ttftMs: ttftStats,
      tpotMs: tpotStats,
      itlMs: itlStats,
      e2eMs,
    };
  });

  return {
    schema: 'kvlens.benchmark/v1',
    createdAt: '2026-01-01T00:00:00.000Z',
    endpoint: 'http://127.0.0.1:8000/v1',
    model: 'Qwen2.5-32B-Instruct-FP8',
    hardwareNote: 'Synthetic example on 2x L40S topology; not real measurements.',
    synthetic: true,
    config: {
      concurrencyLevels: [1, 4, 8, 16, 32, 64],
      requestsPerLevel: 96,
      inputTokens: 1024,
      outputTokens: 256,
      sharedPrefixTokens: 0,
      temperature: 0,
    },
    levels,
  };
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function round2(v: number, digits = 2): number {
  const m = 10 ** digits;
  return Math.round(v * m) / m;
}
