import { describe, expect, it } from 'vitest';
import { findGpu, findModel, findQuant } from '../data/hardware';
import {
  applyCalibrationProfile,
  createCalibrationProfile,
  getCalibrationFingerprint,
} from './calibrationProfile';
import {
  calibrateHardwareFromBenchmark,
  comparePredictionToBenchmark,
  createSyntheticBenchmark,
  generateSyntheticBenchmark,
  getLevelFirstTtftStats,
  getLevelMode,
  parseBenchmarkReport,
  type PredictionComparisonPoint,
} from './benchmark';
import type { BenchSummaryStats, BenchmarkReport, HardwareConfig } from './types';

function makeDefaultHw(overrides: Partial<HardwareConfig> = {}): HardwareConfig {
  return {
    model: findModel('qwen2.5-32b'),
    gpu: findGpu('l40s'),
    quant: findQuant('fp8'),
    kvBytes: 1,
    gpuMemoryUtilization: 0.9,
    activationOverheadGiB: 2,
    bwEfficiency: 0.72,
    mfu: 0.45,
    maxModelLen: 16384,
    ...overrides,
  };
}

function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function medianAbsTpotError(points: PredictionComparisonPoint[]): number {
  return median(points.map((p) => Math.abs(p.predictedTpotMs / p.measuredTpotMs - 1)));
}

function medianSignedTpotBias(points: PredictionComparisonPoint[]): number {
  return median(points.map((p) => p.predictedTpotMs / p.measuredTpotMs - 1));
}

function toV1Report(sample: BenchmarkReport): BenchmarkReport {
  const v1 = JSON.parse(JSON.stringify(sample)) as BenchmarkReport;
  v1.schema = 'kvlens.benchmark/v1';
  delete v1.config.mode;
  delete v1.config.qpsLevels;
  for (const level of v1.levels) {
    delete level.mode;
    delete level.ttftFirstMs;
    delete level.offeredQps;
  }
  return v1;
}

function shiftStats(stats: BenchSummaryStats, deltaMs: number): BenchSummaryStats {
  return {
    mean: stats.mean + deltaMs,
    p50: stats.p50 + deltaMs,
    p90: stats.p90 + deltaMs,
    p95: stats.p95 + deltaMs,
    p99: stats.p99 + deltaMs,
    min: stats.min + deltaMs,
    max: stats.max + deltaMs,
  };
}

describe('parseBenchmarkReport and v1/v2 compatibility', () => {
  it('accepts v1 reports and preserves v1 closed-loop comparison behavior', () => {
    const v1 = toV1Report(createSyntheticBenchmark());
    const parsed = parseBenchmarkReport(JSON.parse(JSON.stringify(v1)));
    expect(parsed.schema).toBe('kvlens.benchmark/v1');

    const points = comparePredictionToBenchmark(parsed, makeDefaultHw(), 2);
    expect(points).toHaveLength(parsed.levels.length);
    points.forEach((p, i) => {
      const level = parsed.levels[i];
      expect(p.mode).toBe('closed-loop');
      expect(p.load).toBe(level.concurrency);
      expect(p.concurrency).toBe(level.concurrency);
      expect(p.offeredQps).toBeUndefined();
      expect(p.predictedTtftP50Ms).toBe(p.predictedTtftFirstP50Ms);
      expect(p.measuredTtftFirstP50Ms).toBe(level.ttftMs.p50);
      expect(p.measuredTtftP50Ms).toBe(level.ttftMs.p50);
      expect(p.measuredThroughput).toBe(level.outputTokensPerSec);
    });
  });

  it('accepts v2 reports and optional ttftFirstMs fallback, keeping extra fields', () => {
    const sample = createSyntheticBenchmark();
    expect(sample.schema).toBe('kvlens.benchmark/v2');
    const withExtras: BenchmarkReport = {
      ...sample,
      metadata: { methodology: 'test metadata' },
      levels: sample.levels.map((l) => ({
        ...l,
        topErrors: [{ message: 'timeout', count: 1 }],
        reasoningTokens: { mean: 0, p50: 0, p90: 0, p95: 0, p99: 0, min: 0, max: 0 },
      })),
    };
    const parsed = parseBenchmarkReport(withExtras);
    expect(parsed.levels[0].topErrors).toEqual([{ message: 'timeout', count: 1 }]);
    expect(parsed.metadata?.methodology).toBe('test metadata');

    const v2NoFirst = JSON.parse(JSON.stringify(sample)) as BenchmarkReport;
    for (const l of v2NoFirst.levels) delete l.ttftFirstMs;
    const parsedNoFirst = parseBenchmarkReport(v2NoFirst);
    expect(getLevelFirstTtftStats(parsedNoFirst.levels[0])).toBe(parsedNoFirst.levels[0].ttftMs);
    for (const p of comparePredictionToBenchmark(parsedNoFirst, makeDefaultHw(), 2)) {
      expect(p.predictedTtftP50Ms).toBe(p.predictedTtftFirstP50Ms);
    }
  });

  it('rejects unknown schemas, non-objects, empty levels, and malformed level entries', () => {
    const sample = createSyntheticBenchmark();
    expect(() => parseBenchmarkReport({ ...sample, schema: 'kvlens.benchmark/v3' })).toThrow(
      'Unsupported schema: expected "kvlens.benchmark/v1" or "kvlens.benchmark/v2"',
    );
    expect(() => parseBenchmarkReport({ hello: 1 })).toThrow();
    expect(() => parseBenchmarkReport(null)).toThrow();
    expect(() => parseBenchmarkReport({ ...sample, levels: [] })).toThrow();
    expect(() => parseBenchmarkReport({ schema: 'kvlens.benchmark/v1', levels: [{}] })).toThrow();
    expect(() =>
      parseBenchmarkReport({ ...sample, levels: [{ ...sample.levels[0], concurrency: NaN }] }),
    ).toThrow();
    expect(() =>
      parseBenchmarkReport({ ...sample, levels: [{ ...sample.levels[0], concurrency: '4' }] }),
    ).toThrow();
    expect(() =>
      parseBenchmarkReport({ ...sample, levels: [{ ...sample.levels[0], ttftMs: undefined }] }),
    ).toThrow();
    expect(() =>
      parseBenchmarkReport({
        ...sample,
        levels: [{ ...sample.levels[0], tpotMs: { ...sample.levels[0].tpotMs, p50: 'fast' } }],
      }),
    ).toThrow();
  });
});

describe('closed-loop calibration on createSyntheticBenchmark', () => {
  it('lowers bwEfficiency toward true silicon and reduces TPOT error and median bias', () => {
    const sample = createSyntheticBenchmark();
    expect(sample.synthetic).toBe(true);
    expect(sample.hardwareNote).toBe('Synthetic example on 2x L40S topology; not real measurements.');
    expect(parseBenchmarkReport(sample).levels.length).toBe(6);

    const hw = makeDefaultHw({ bwEfficiency: 0.72, mfu: 0.45 });
    const before = comparePredictionToBenchmark(sample, hw, 2);
    const cal = calibrateHardwareFromBenchmark(sample, hw, 2);
    const after = comparePredictionToBenchmark(sample, cal.hardware, 2);

    expect(cal.previousBwEfficiency).toBe(0.72);
    expect(cal.previousMfu).toBe(0.45);
    expect(cal.hardware.bwEfficiency).toBeLessThan(0.72);
    expect(cal.hardware.bwEfficiency).toBeGreaterThan(0.2);

    expect(medianAbsTpotError(after)).toBeLessThanOrEqual(medianAbsTpotError(before));
    expect(medianAbsTpotError(after)).toBeLessThan(medianAbsTpotError(before));
    expect(Math.abs(medianSignedTpotBias(after))).toBeLessThan(
      Math.abs(medianSignedTpotBias(before)),
    );

    const l16 = sample.levels.find((l) => l.concurrency === 16)!;
    const pBefore16 = before.find((p) => p.concurrency === 16)!;
    const pAfter16 = after.find((p) => p.concurrency === 16)!;
    expect(Math.abs(pAfter16.predictedTpotMs - l16.tpotMs.p50)).toBeLessThan(
      Math.abs(pBefore16.predictedTpotMs - l16.tpotMs.p50),
    );
  });

  it('moves bwEfficiency down when measured TPOT is uniformly slower than predicted', () => {
    const sample = createSyntheticBenchmark();
    const slower: BenchmarkReport = {
      ...sample,
      levels: sample.levels.map((l) => ({
        ...l,
        tpotMs: { ...l.tpotMs, p50: l.tpotMs.p50 * 1.3 },
      })),
    };
    const hw = makeDefaultHw();
    const cal = calibrateHardwareFromBenchmark(slower, hw, 2);
    expect(cal.tpotRatioBefore).toBeGreaterThan(1);
    expect(cal.hardware.bwEfficiency).toBeLessThan(hw.bwEfficiency);
  });

  it('returns unchanged hardware copy and unit ratios when levels are empty', () => {
    const sample = createSyntheticBenchmark();
    const empty = calibrateHardwareFromBenchmark({ ...sample, levels: [] }, makeDefaultHw(), 2);
    expect(empty.hardware).toEqual(makeDefaultHw());
    expect(empty.hardware).not.toBe(makeDefaultHw());
    expect(empty.tpotRatioBefore).toBe(1);
    expect(empty.ttftRatioBefore).toBe(1);
    expect(empty.mode).toBe('closed-loop');
  });
});

describe('reasoning v2 TTFT separation', () => {
  function makeReasoningReport(base: BenchmarkReport, extraAnswerMs: number, bumpReasoning: boolean): BenchmarkReport {
    return {
      ...base,
      levels: base.levels.map((l) => {
        const first = l.ttftFirstMs ?? l.ttftMs;
        const reasoningMean = bumpReasoning ? 40 + (extraAnswerMs + 1000) / l.tpotMs.p50 : 40;
        const thinkingMs = extraAnswerMs + 40 * l.tpotMs.p50;
        return {
          ...l,
          reasoningTokens: {
            mean: reasoningMean,
            p50: reasoningMean,
            p90: reasoningMean * 1.2,
            p95: reasoningMean * 1.3,
            p99: reasoningMean * 1.5,
            min: reasoningMean * 0.5,
            max: reasoningMean * 1.8,
          },
          ttftFirstMs: { ...first },
          ttftMs: shiftStats(first, thinkingMs),
        };
      }),
    };
  }

  it('calibrates MFU from ttftFirstMs, unaffected by answer thinking time in ttftMs', () => {
    const base = createSyntheticBenchmark();
    const hw = makeDefaultHw();
    const calPlain = calibrateHardwareFromBenchmark(base, hw, 2);
    const reasoning40 = makeReasoningReport(base, 0, false);
    const reasoningPlus1000ms = makeReasoningReport(base, 1000, false);
    const reasoningPlus1000msMoreTokens = makeReasoningReport(base, 1000, true);

    const cal1 = calibrateHardwareFromBenchmark(reasoning40, hw, 2);
    const cal2 = calibrateHardwareFromBenchmark(reasoningPlus1000ms, hw, 2);
    const cal2Tokens = calibrateHardwareFromBenchmark(reasoningPlus1000msMoreTokens, hw, 2);

    expect(Math.abs(cal1.hardware.mfu - cal2.hardware.mfu)).toBeLessThan(0.01);
    expect(Math.abs(cal1.hardware.mfu - cal2Tokens.hardware.mfu)).toBeLessThan(0.01);
    expect(Math.abs(cal1.hardware.mfu - calPlain.hardware.mfu)).toBeLessThan(0.01);

    const points = comparePredictionToBenchmark(reasoning40, hw, 2);
    points.forEach((p, i) => {
      const level = reasoning40.levels[i];
      expect(p.measuredTtftP50Ms).toBe(level.ttftMs.p50);
      expect(p.measuredTtftFirstP50Ms).toBe(level.ttftFirstMs!.p50);
      expect(p.predictedTtftP50Ms).toBeGreaterThan(p.predictedTtftFirstP50Ms);
    });
  });

  it('decreases MFU when measured first-token prefill is slower than predicted', () => {
    const sample = createSyntheticBenchmark();
    const slowPrefill: BenchmarkReport = {
      ...sample,
      levels: sample.levels.map((l) => {
        const first = l.ttftFirstMs!;
        return {
          ...l,
          ttftFirstMs: shiftStats(first, first.p50 * 0.5),
          ttftMs: shiftStats(first, first.p50 * 0.5),
        };
      }),
    };
    const hw = makeDefaultHw();
    const cal = calibrateHardwareFromBenchmark(slowPrefill, hw, 2);
    expect(cal.hardware.mfu).toBeLessThan(hw.mfu);
    expect(cal.ttftRatioBefore).toBeGreaterThan(1);
  });
});

describe('open-loop fitting and overload queueing', () => {
  it('uses offered QPS as load and predicts monotonically rising first-token TTFT', () => {
    const report = generateSyntheticBenchmark({
      mode: 'open-loop',
      tp: 2,
      modelId: 'qwen2.5-32b',
      gpuId: 'l40s',
      quantId: 'fp8',
      qpsLevels: [1, 2, 4, 8, 16, 32],
      bwEfficiency: 0.6,
      mfu: 0.34,
    });

    expect(report.schema).toBe('kvlens.benchmark/v2');
    expect(report.synthetic).toBe(true);
    expect(report.config.mode).toBe('open-loop');
    expect(report.config.concurrencyLevels).toEqual([]);
    expect(report.config.qpsLevels).toEqual([1, 2, 4, 8, 16, 32]);

    const parsed = parseBenchmarkReport(JSON.parse(JSON.stringify(report)));
    const hw = makeDefaultHw();
    const points = comparePredictionToBenchmark(parsed, hw, 2);
    expect(points).toHaveLength(6);

    points.forEach((p, i) => {
      const level = parsed.levels[i];
      expect(p.mode).toBe('open-loop');
      expect(p.offeredQps).toBe(level.offeredQps);
      expect(p.load).toBe(level.offeredQps);
      expect(p.concurrency).toBe(level.concurrency);
      expect(Number.isFinite(p.predictedTtftFirstP50Ms)).toBe(true);
      expect(Number.isFinite(p.predictedTpotMs)).toBe(true);
      expect(level.rps).toBeLessThanOrEqual((level.offeredQps ?? 0) * 1.001);
      expect(Math.abs(level.rps - level.requests / level.durationSec)).toBeLessThan(0.01);
    });

    for (let i = 1; i < points.length; i += 1) {
      expect(points[i].predictedTtftFirstP50Ms).toBeGreaterThan(
        points[i - 1].predictedTtftFirstP50Ms,
      );
    }
    expect(points[points.length - 1].predictedTtftFirstP50Ms).toBeGreaterThan(
      points[0].predictedTtftFirstP50Ms,
    );

    const cal = calibrateHardwareFromBenchmark(parsed, makeDefaultHw({ bwEfficiency: 0.72 }), 2);
    expect(cal.mode).toBe('open-loop');
  });
});

describe('fingerprint and calibration profile integration', () => {
  it('returns topology fingerprint and mode and round-trips through CalibrationProfile', () => {
    const sample = createSyntheticBenchmark();
    const hw = makeDefaultHw();
    const cal = calibrateHardwareFromBenchmark(sample, hw, 2);
    expect(cal.fingerprint).toBe(getCalibrationFingerprint(hw, 2));
    expect(cal.mode).toBe('closed-loop');

    const profile = createCalibrationProfile({
      hw,
      tp: 2,
      bwEfficiency: cal.hardware.bwEfficiency,
      mfu: cal.hardware.mfu,
      mode: cal.mode,
      sourceCreatedAt: sample.createdAt,
    });
    expect(profile.fingerprint).toBe(getCalibrationFingerprint(hw, 2));
    const applied = applyCalibrationProfile(hw, 2, { [profile.fingerprint]: profile });
    expect(applied.profile).toBeDefined();
    expect(applied.hardware.bwEfficiency).toBe(cal.hardware.bwEfficiency);
    expect(applied.hardware.mfu).toBe(cal.hardware.mfu);
  });
});

describe('general synthetic generator and mode helpers', () => {
  it('generates consistent closed-loop and open-loop reports across diverse topologies', () => {
    const mlaClosed = generateSyntheticBenchmark({
      modelId: 'deepseek-v3',
      gpuId: 'h20-96',
      quantId: 'fp8',
      kvBytes: 1,
      tp: 8,
      mode: 'closed-loop',
      concurrencyLevels: [1, 8, 32],
      sharedPrefixTokens: 512,
      inputTokens: 2048,
      outputTokens: 512,
      modelLabel: 'DeepSeek-V3 Custom Label',
    });
    expect(mlaClosed.synthetic).toBe(true);
    expect(mlaClosed.model).toBe('DeepSeek-V3 Custom Label');
    expect(mlaClosed.hardwareNote).toContain('generated from physics model, not real GPU measurements.');
    expect(mlaClosed.hardwareNote).toContain('TP=8');
    expect(parseBenchmarkReport(mlaClosed).levels).toHaveLength(3);
    for (const l of mlaClosed.levels) {
      const impliedRps = l.concurrency / (l.e2eMs.mean / 1000);
      expect(Math.abs(l.rps / impliedRps - 1)).toBeLessThan(0.05);
    }

    const moeOpen = generateSyntheticBenchmark({
      modelId: 'qwen3-235b-a22b',
      gpuId: 'b200-sxm',
      quantId: 'fp8',
      tp: 8,
      mode: 'open-loop',
      qpsLevels: [2, 4, 8, 12, 16],
      hardwareNote: 'Custom lab note TP=8',
    });
    expect(moeOpen.hardwareNote).toBe('Custom lab note TP=8');
    expect(moeOpen.config.qpsLevels).toEqual([2, 4, 8, 12, 16]);
    const moePoints = comparePredictionToBenchmark(moeOpen, makeDefaultHw(), 8);
    for (let i = 1; i < moePoints.length; i += 1) {
      expect(moePoints[i].predictedTtftFirstP50Ms).toBeGreaterThan(
        moePoints[i - 1].predictedTtftFirstP50Ms,
      );
    }
  });

  it('resolves level mode and first-token TTFT via fallback chain', () => {
    const sample = createSyntheticBenchmark();
    const report: BenchmarkReport = {
      ...sample,
      config: { ...sample.config, mode: 'open-loop' },
    };
    const closedLevel = { ...sample.levels[0], mode: 'closed-loop' as const };
    const defaultLevel = { ...sample.levels[0], mode: undefined };
    expect(getLevelMode(closedLevel, report)).toBe('closed-loop');
    expect(getLevelMode(defaultLevel, report)).toBe('open-loop');
    expect(getLevelMode(defaultLevel, { ...sample, config: { ...sample.config, mode: undefined } })).toBe(
      'closed-loop',
    );
    expect(getLevelFirstTtftStats(closedLevel)).toBe(closedLevel.ttftFirstMs);
    const v1Level = { ...closedLevel, ttftFirstMs: undefined };
    expect(getLevelFirstTtftStats(v1Level)).toBe(v1Level.ttftMs);
  });
});
