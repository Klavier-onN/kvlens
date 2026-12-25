import { describe, expect, it } from 'vitest';
import { parseBenchmarkReport, getLevelMode } from '../engine/benchmark';
import { GPUS, MODELS } from './hardware';
import { EXAMPLE_REPORTS } from './exampleReports';

describe('EXAMPLE_REPORTS', () => {
  it('contains exactly four unique example reports', () => {
    expect(EXAMPLE_REPORTS).toHaveLength(4);
    const ids = new Set(EXAMPLE_REPORTS.map((entry) => entry.id));
    expect(ids.size).toBe(4);
  });

  it('contains four distinct built-in GPUs and both open-loop and closed-loop modes', () => {
    const gpuIds = new Set(EXAMPLE_REPORTS.map((entry) => entry.gpuId));
    expect(gpuIds.size).toBe(4);

    const modes = EXAMPLE_REPORTS.map((entry) => entry.report.config.mode ?? 'closed-loop');
    expect(modes).toContain('open-loop');
    expect(modes).toContain('closed-loop');
  });

  it.each(EXAMPLE_REPORTS.map((entry) => [entry.id, entry] as const))(
    'validates report %s',
    (_id, entry) => {
      expect(entry.filename).toBe(`${entry.id}.json`);
      expect(MODELS.some((m) => m.id === entry.modelId)).toBe(true);
      expect(GPUS.some((g) => g.id === entry.gpuId)).toBe(true);

      const parsed = parseBenchmarkReport(entry.report);
      expect(parsed.schema).toBe('kvlens.benchmark/v2');
      expect(parsed.synthetic).toBe(true);
      expect(parsed.hardwareNote).toEqual(expect.stringMatching(/synthetic/i));
      expect(parsed.hardwareNote).toEqual(expect.stringMatching(/not real GPU measurements/i));

      expect(parsed.levels.length).toBeGreaterThan(0);
      for (const level of parsed.levels) {
        expect(Number.isFinite(level.ttftMs.p50)).toBe(true);
        expect(level.ttftMs.p50).toBeGreaterThan(0);
        expect(Number.isFinite(level.tpotMs.p50)).toBe(true);
        expect(level.tpotMs.p50).toBeGreaterThan(0);
      }

      if (entry.id === 'mi300x-qwen3-30b-openloop') {
        const offered = parsed.levels.map((l) => l.offeredQps);
        expect(offered).toEqual(parsed.config.qpsLevels);
        expect(parsed.levels.every((l) => getLevelMode(l, parsed) === 'open-loop')).toBe(true);
        const ttfts = parsed.levels.map((l) => l.ttftMs.p50);
        for (let i = 1; i < ttfts.length; i += 1) {
          expect(ttfts[i]).toBeGreaterThan(ttfts[i - 1]);
        }
        // Ladder covers both non-overloaded (rps tracks offered QPS) and saturated regimes.
        expect(parsed.levels[0].rps).toBeGreaterThanOrEqual((offered[0] ?? 0) * 0.95);
        const last = parsed.levels[parsed.levels.length - 1];
        expect(last.rps).toBeLessThan(last.offeredQps ?? 0);
      }
    },
  );
});
