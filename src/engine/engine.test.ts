import { describe, expect, it } from 'vitest';
import { findGpu, findModel, findQuant } from '../data/hardware';
import {
  GIB,
  getKvBytesPerGpuToken,
  getKvBytesPerTokenFull,
  getWeightsTotalBytes,
} from './memory';
import {
  buildLaunchCommands,
  computeCandidatePlan,
  estimateDecodeStepMs,
  planDeployment,
} from './planner';
import { BLOCK_FREE, InferenceSimulator, type SimulatorConfig } from './simulator';
import {
  calibrateHardwareFromBenchmark,
  createSyntheticBenchmark,
  parseBenchmarkReport,
} from './benchmark';
import type { HardwareConfig, PlannerOptions, WorkloadConfig } from './types';

function makeHw(overrides: Partial<HardwareConfig> = {}): HardwareConfig {
  return {
    model: findModel('llama3.1-8b'),
    gpu: findGpu('h100-sxm'),
    quant: findQuant('bf16'),
    kvBytes: 2,
    gpuMemoryUtilization: 0.9,
    activationOverheadGiB: 2,
    bwEfficiency: 0.72,
    mfu: 0.42,
    maxModelLen: 16384,
    ...overrides,
  };
}

function makeWorkload(overrides: Partial<WorkloadConfig> = {}): WorkloadConfig {
  return {
    avgInputTokens: 1024,
    avgOutputTokens: 256,
    sharedPrefixTokens: 512,
    targetQps: 4,
    sloTtftMs: 2000,
    sloTpotMs: 40,
    maxNumSeqs: 128,
    ...overrides,
  };
}

function makePlannerOptions(overrides: Partial<PlannerOptions> = {}): PlannerOptions {
  return {
    gpuCount: 8,
    enablePrefixCaching: true,
    enableChunkedPrefill: true,
    ...overrides,
  };
}

function makeSimConfig(overrides: Partial<SimulatorConfig> = {}): SimulatorConfig {
  return {
    hardware: makeHw(),
    tp: 1,
    arrivalRate: 4,
    avgInputTokens: 1024,
    avgOutputTokens: 256,
    sharedPrefixTokens: 512,
    templates: 2,
    maxNumSeqs: 64,
    maxNumBatchedTokens: 1024,
    enableChunkedPrefill: true,
    enablePrefixCaching: true,
    enablePreemption: true,
    trafficPattern: 'poisson',
    seed: 42,
    ...overrides,
  };
}

describe('memory and KV formulas', () => {
  it('computes exact GQA KV bytes per token for Llama-3.1-8B FP16', () => {
    const model = findModel('llama3.1-8b');
    expect(getKvBytesPerTokenFull(model, 2)).toBe(2 * 32 * 8 * 128 * 2);
    expect(getKvBytesPerGpuToken(model, 2, 1)).toBe(131072);
    expect(getKvBytesPerGpuToken(model, 2, 2)).toBe(65536);
  });

  it('keeps MLA latent KV replicated per TP rank while sharding GQA', () => {
    const model = findModel('deepseek-v3');
    const full = getKvBytesPerTokenFull(model, 2);
    expect(full).toBe(61 * (512 + 64) * 2);
    expect(getKvBytesPerGpuToken(model, 2, 1)).toBe(full);
    expect(getKvBytesPerGpuToken(model, 2, 8)).toBe(full);
  });

  it('converts vendor decimal GB to binary GiB correctly', () => {
    const plan = computeCandidatePlan(
      makeHw(),
      makeWorkload(),
      makePlannerOptions({ gpuCount: 1 }),
      1,
    );
    expect(plan.gpuTotalGiB).toBeCloseTo((80 * 1e9) / GIB, 5);
    expect(plan.gpuTotalGiB).toBeCloseTo(74.51, 1);
  });
});

describe('deployment planner and launch commands', () => {
  it('requires TP >= 2 to fit Qwen2.5-32B BF16 on L40S 48GB', () => {
    const hw = makeHw({
      model: findModel('qwen2.5-32b'),
      gpu: findGpu('l40s'),
    });
    const result = planDeployment(hw, makeWorkload(), makePlannerOptions({ gpuCount: 4 }));
    const tp1 = result.candidates.find((c) => c.tp === 1)!;
    const tp2 = result.candidates.find((c) => c.tp === 2)!;
    expect(tp1.fits).toBe(false);
    expect(tp2.fits).toBe(true);
    expect(result.minTpForMemory).toBe(2);
    expect(result.recommended?.tp).toBeGreaterThanOrEqual(2);
  });

  it('estimates Llama-8B batch-1 decode on H100 within a realistic envelope', () => {
    const hw = makeHw();
    const stepMs = estimateDecodeStepMs(hw.model, hw.gpu, hw.quant, hw, 1, 1, 1200);
    expect(stepMs).toBeGreaterThan(5);
    expect(stepMs).toBeLessThan(14);
  });

  it('generates framework-accurate vLLM and SGLang flags', () => {
    const hw = makeHw({ kvBytes: 1 });
    const candidate = { tp: 4, suggestedMaxNumSeqs: 64 };
    const opts = makePlannerOptions({ enablePrefixCaching: false, enableChunkedPrefill: true });
    const cmds = buildLaunchCommands(
      hw.model,
      hw.quant,
      hw,
      candidate,
      opts,
      'my-model',
      'org/custom-repo',
    );
    expect(cmds.vllm).toContain('vllm serve org/custom-repo');
    expect(cmds.vllm).toContain('--tensor-parallel-size 4');
    expect(cmds.vllm).toContain('--kv-cache-dtype fp8');
    expect(cmds.vllm).not.toContain('--enable-prefix-caching');
    expect(cmds.sglang).toContain('--tp 4');
    expect(cmds.sglang).toContain('--disable-radix-cache');
    expect(cmds.sglang).toContain('--kv-cache-dtype fp8_e4m3');
  });

  it('warns when FP8 weight quantization is selected on non-FP8 GPUs', () => {
    const hw = makeHw({
      gpu: findGpu('a100-80'),
      quant: findQuant('fp8'),
    });
    const plan = computeCandidatePlan(hw, makeWorkload(), makePlannerOptions({ gpuCount: 1 }), 1);
    expect(plan.fits).toBe(false);
    expect(plan.warnings.some((w) => w.code === 'fp8-unsupported')).toBe(true);
  });

  it('weights shrink predictably under quantization', () => {
    const model = findModel('qwen2.5-72b');
    const bf16 = getWeightsTotalBytes(model, findQuant('bf16'));
    const int4 = getWeightsTotalBytes(model, findQuant('int4'));
    expect(int4 / bf16).toBeCloseTo(0.28, 2);
  });
});

describe('continuous batching simulator', () => {
  it('advances simulation time once per forward pass and matches single-stream ITL physics', () => {
    const hw = makeHw();
    const sim = new InferenceSimulator(
      makeSimConfig({
        hardware: hw,
        tp: 1,
        arrivalRate: 0.25,
        avgInputTokens: 128,
        avgOutputTokens: 32,
        sharedPrefixTokens: 0,
        templates: 1,
      }),
    );
    sim.advanceBy(60000);
    const snap = sim.getSnapshot();
    expect(snap.simTimeMs).toBeGreaterThanOrEqual(60000);
    expect(snap.simTimeMs).toBeLessThan(60100);
    expect(snap.completedCount).toBeGreaterThan(8);

    const expectedStepMs = estimateDecodeStepMs(hw.model, hw.gpu, hw.quant, hw, 1, 1, 140);
    expect(snap.tpotMeanMs).toBeGreaterThan(expectedStepMs * 0.8);
    expect(snap.tpotMeanMs).toBeLessThan(expectedStepMs * 1.25);

    const a = new InferenceSimulator(makeSimConfig({ arrivalRate: 50 }));
    for (let i = 0; i < 20; i += 1) {
      const before = a.getSnapshot().simTimeMs;
      a.advanceBy(250);
      const after = a.getSnapshot().simTimeMs;
      expect(after).toBeGreaterThan(before);
      expect(after - before).toBeGreaterThanOrEqual(250 - 1e-6);
      expect(after - before).toBeLessThan(350);
    }
  });

  it('produces chunk-size independent arrivals for sparse Poisson and burst traffic', () => {
    for (const trafficPattern of ['poisson', 'burst'] as const) {
      const cfg = makeSimConfig({ trafficPattern, arrivalRate: 0.3 });
      const coarse = new InferenceSimulator(cfg);
      const fine = new InferenceSimulator(cfg);
      coarse.advanceBy(60000);
      for (let t = 0; t < 60000; t += 500) {
        fine.advanceBy(500);
      }
      const a = coarse.getSnapshot();
      const b = fine.getSnapshot();
      expect(Math.abs(a.simTimeMs - 60000)).toBeLessThan(1e-6);
      expect(a.completedCount).toBe(b.completedCount);
      expect(a.completedCount).toBeGreaterThan(5);
      expect(a.droppedArrivals).toBe(b.droppedArrivals);
    }
  });

  it('is deterministic for a fixed seed', () => {
    const a = new InferenceSimulator(makeSimConfig());
    const b = new InferenceSimulator(makeSimConfig());
    a.advanceBy(30000);
    b.advanceBy(30000);
    const sa = a.getSnapshot();
    const sb = b.getSnapshot();
    expect(sa.completedCount).toBe(sb.completedCount);
    expect(sa.preemptions).toBe(sb.preemptions);
    expect(sa.usedKvRatio).toBeCloseTo(sb.usedKvRatio, 8);
    expect(sa.history).toEqual(sb.history);
  });

  it('conserves KV blocks under KV-pool pressure, preemption, and cache eviction', () => {
    const sim = new InferenceSimulator(
      makeSimConfig({
        hardware: makeHw({ gpu: findGpu('rtx4090'), maxModelLen: 8192 }),
        arrivalRate: 5,
        avgInputTokens: 2600,
        avgOutputTokens: 900,
        sharedPrefixTokens: 512,
        maxNumSeqs: 256,
        maxNumBatchedTokens: 2048,
      }),
    );
    for (let i = 0; i < 12; i += 1) {
      sim.advanceBy(5000);
      const check = sim.verifyBlockInvariants();
      expect(check.ok, check.message).toBe(true);
      const snap = sim.getSnapshot();
      expect(snap.freeBlocks + snap.evictableCachedBlocks + snap.sharedActiveBlocks + snap.privatePrefillBlocks + snap.privateDecodeBlocks).toBe(snap.totalBlocks);
    }
    expect(sim.getSnapshot().preemptions).toBeGreaterThan(0);
  });

  it('raises prefix hit rate and lowers TTFT when prefix caching is enabled', () => {
    const base = makeSimConfig({
      arrivalRate: 6,
      avgInputTokens: 1024,
      sharedPrefixTokens: 768,
      templates: 1,
    });
    const withCache = new InferenceSimulator({ ...base, enablePrefixCaching: true });
    const withoutCache = new InferenceSimulator({ ...base, enablePrefixCaching: false });
    withCache.advanceBy(60000);
    withoutCache.advanceBy(60000);
    const a = withCache.getSnapshot();
    const b = withoutCache.getSnapshot();
    expect(a.windowPrefixHitRate).toBeGreaterThan(0.5);
    expect(b.windowPrefixHitRate).toBe(0);
    expect(a.ttftP50Ms).toBeLessThan(b.ttftP50Ms);
  });

  it('reduces inter-token stalls with chunked prefill compared to prefill-priority', () => {
    const base = makeSimConfig({
      arrivalRate: 5,
      avgInputTokens: 1536,
      avgOutputTokens: 200,
      sharedPrefixTokens: 0,
      templates: 4,
      maxNumBatchedTokens: 1536,
      enablePrefixCaching: false,
    });
    const chunked = new InferenceSimulator({ ...base, enableChunkedPrefill: true });
    const unchunked = new InferenceSimulator({ ...base, enableChunkedPrefill: false });
    chunked.advanceBy(45000);
    unchunked.advanceBy(45000);
    const c = chunked.getSnapshot();
    const u = unchunked.getSnapshot();
    expect(c.tpotP95Ms).toBeLessThan(u.tpotP95Ms);
  });

  it('supports live traffic-pattern and prefix-cache toggles without stale scheduled arrivals', () => {
    const sim = new InferenceSimulator(makeSimConfig({ arrivalRate: 2 }));
    sim.advanceBy(5000);
    sim.updateConfig(makeSimConfig({ arrivalRate: 20, trafficPattern: 'burst' }));
    sim.advanceBy(10000);
    expect(sim.verifyBlockInvariants().ok).toBe(true);
    sim.updateConfig(makeSimConfig({ enablePrefixCaching: false }));
    sim.advanceBy(15000);
    expect(sim.getSnapshot().windowPrefixHitRate).toBe(0);
    for (let i = 0; i < sim.totalBlocks; i += 1) {
      expect(sim.blockStates[i]).toBeGreaterThanOrEqual(BLOCK_FREE);
    }
  });
});

describe('benchmark calibration', () => {
  it('parses valid benchmark JSON and rejects malformed payloads', () => {
    const sample = createSyntheticBenchmark();
    expect(parseBenchmarkReport(JSON.parse(JSON.stringify(sample))).levels.length).toBeGreaterThan(3);
    expect(() => parseBenchmarkReport({ hello: 1 })).toThrow();
    expect(() => parseBenchmarkReport({ schema: 'kvlens.benchmark/v1', levels: [{}] })).toThrow();
  });

  it('calibrates efficiency assumptions toward measured TPOT', () => {
    const hw = makeHw({
      model: findModel('qwen2.5-32b'),
      gpu: findGpu('l40s'),
      quant: findQuant('fp8'),
      kvBytes: 1,
    });
    const sample = createSyntheticBenchmark();
    // Synthetic sample was generated with bwEfficiency 0.61 vs default 0.72, so calibration should lower it.
    const result = calibrateHardwareFromBenchmark(sample, hw, 2);
    expect(result.hardware.bwEfficiency).toBeLessThan(hw.bwEfficiency);
    const before = estimateDecodeStepMs(hw.model, hw.gpu, hw.quant, hw, 2, 16, 1152);
    const after = estimateDecodeStepMs(
      result.hardware.model,
      result.hardware.gpu,
      result.hardware.quant,
      result.hardware,
      2,
      16,
      1152,
    );
    const measured = sample.levels.find((l) => l.concurrency === 16)!.tpotMs.p50;
    expect(Math.abs(after - measured)).toBeLessThan(Math.abs(before - measured));
  });
});
