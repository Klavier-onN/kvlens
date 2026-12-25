import { describe, expect, it } from 'vitest';
import { findGpu, findModel, findQuant } from '../data/hardware';
import {
  DEFAULT_TOKEN_BUDGET,
  estimateDecodePassMs,
  estimateForwardPassMs,
  estimatePrefillServiceMs,
  estimateTpCommMs,
} from './physics';
import { estimateDecodeStepMs, planDeployment } from './planner';
import { InferenceSimulator, type SimulatorConfig } from './simulator';
import {
  applyCalibrationProfile,
  createCalibrationProfile,
} from './calibrationProfile';
import type { CalibrationProfilesMap, HardwareConfig } from './types';

function makeHw(overrides: Partial<HardwareConfig> = {}): HardwareConfig {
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

describe('unified forward-pass physics', () => {
  it('uses alpha-beta ring AllReduce terms and zero comm at TP=1', () => {
    const model = findModel('qwen3-32b');
    const gpu = findGpu('h100-sxm');
    expect(estimateTpCommMs(model, gpu, 1, 1024)).toBe(0);
    const small = estimateTpCommMs(model, gpu, 2, 16);
    const large = estimateTpCommMs(model, gpu, 2, 1024);
    expect(small).toBeGreaterThan(0);
    expect(large).toBeGreaterThan(small);
    // Larger TP increases ring steps and per-rank reduction traffic term.
    expect(estimateTpCommMs(model, gpu, 8, 1024)).toBeGreaterThan(
      estimateTpCommMs(model, gpu, 2, 1024),
    );
  });

  it('shares identical decode step physics between planner and simulator primitive', () => {
    const hw = makeHw();
    const step = estimateDecodeStepMs(hw.model, hw.gpu, hw.quant, hw, 2, 8, 2048);
    const pass = estimateDecodePassMs(hw.model, hw.gpu, hw.quant, hw, 2, 8, 2048);
    const forward = estimateForwardPassMs(hw.model, hw.gpu, hw.quant, hw, 2, {
      prefillChunks: [],
      decodeContexts: new Array(8).fill(2048),
    });
    expect(step).toBe(pass);
    expect(forward).toBeCloseTo(pass, 8);
  });

  it('models chunked prefill by real token-budget passes without hard-coded discounts', () => {
    const hw = makeHw();
    const smallBudgetMs = estimatePrefillServiceMs(hw.model, hw.gpu, hw.quant, hw, 2, 4096, true, 1024);
    const largeBudgetMs = estimatePrefillServiceMs(hw.model, hw.gpu, hw.quant, hw, 2, 4096, true, 4096);
    const unchunkedMs = estimatePrefillServiceMs(hw.model, hw.gpu, hw.quant, hw, 2, 4096, false, 1024);
    // Smaller token budgets mean more passes -> more per-pass overhead and AllReduce startups.
    expect(smallBudgetMs).toBeGreaterThan(largeBudgetMs);
    expect(Math.abs(largeBudgetMs - unchunkedMs)).toBeLessThan(1e-9);
    // A mixed chunked pass reads weights once, not once for prefill plus a discounted decode pass.
    const mixed = estimateForwardPassMs(hw.model, hw.gpu, hw.quant, hw, 2, {
      prefillChunks: [{ tokens: 512, contextStart: 0 }],
      decodeContexts: [1200, 1200, 1200, 1200],
    });
    const pureDecode = estimateDecodePassMs(hw.model, hw.gpu, hw.quant, hw, 2, 4, 1200);
    expect(mixed).toBeGreaterThan(pureDecode);
  });

  it('keeps planner SLO trends aligned with simulator chunked-prefill TPOT behavior', () => {
    const hw = makeHw({ model: findModel('qwen2.5-7b'), quant: findQuant('bf16') });
    const workload = {
      avgInputTokens: 1536,
      avgOutputTokens: 200,
      sharedPrefixTokens: 0,
      targetQps: 10,
      sloTtftMs: 5000,
      sloTpotMs: 200,
      maxNumSeqs: 128,
    };
    const chunked = planDeployment(
      hw,
      workload,
      { gpuCount: 2, enablePrefixCaching: false, enableChunkedPrefill: true },
    ).candidates.find((c) => c.tp === 2)!;
    const unchunked = planDeployment(
      hw,
      workload,
      { gpuCount: 2, enablePrefixCaching: false, enableChunkedPrefill: false },
    ).candidates.find((c) => c.tp === 2)!;
    expect(chunked.tpotUnderLoadMs).toBeLessThan(unchunked.tpotUnderLoadMs);

    const simBase: SimulatorConfig = {
      hardware: hw,
      tp: 2,
      arrivalRate: 10,
      avgInputTokens: 1536,
      avgOutputTokens: 200,
      sharedPrefixTokens: 0,
      templates: 4,
      maxNumSeqs: 128,
      maxNumBatchedTokens: DEFAULT_TOKEN_BUDGET,
      enableChunkedPrefill: true,
      enablePrefixCaching: false,
      enablePreemption: true,
      trafficPattern: 'poisson',
      seed: 7,
    };
    const simC = new InferenceSimulator(simBase);
    const simU = new InferenceSimulator({ ...simBase, enableChunkedPrefill: false });
    simC.advanceBy(60000);
    simU.advanceBy(60000);
    expect(simC.getSnapshot().tpotMeanMs).toBeLessThan(simU.getSnapshot().tpotMeanMs);
  });
});

describe('fingerprint-bound calibration profiles', () => {
  it('binds calibration profiles to model:gpu:quant:kv:tp fingerprint only', () => {
    const hw = makeHw();
    const profile = createCalibrationProfile({
      hw,
      tp: 2,
      bwEfficiency: 0.61,
      mfu: 0.34,
      mode: 'closed-loop',
    });
    const profiles: CalibrationProfilesMap = { [profile.fingerprint]: profile };

    const match2 = applyCalibrationProfile(hw, 2, profiles);
    expect(match2.profile?.fingerprint).toBe(profile.fingerprint);
    expect(match2.hardware.bwEfficiency).toBe(0.61);
    expect(match2.hardware.mfu).toBe(0.34);

    // TP=4 and different KV precision or GPU do not silently inherit the calibration.
    const miss4 = applyCalibrationProfile(hw, 4, profiles);
    expect(miss4.profile).toBeUndefined();
    expect(miss4.hardware.bwEfficiency).toBe(hw.bwEfficiency);

    const missKv = applyCalibrationProfile({ ...hw, kvBytes: 2 }, 2, profiles);
    expect(missKv.profile).toBeUndefined();

    const plan = planDeployment(
      hw,
      {
        avgInputTokens: 1024,
        avgOutputTokens: 256,
        sharedPrefixTokens: 512,
        targetQps: 4,
        sloTtftMs: 800,
        sloTpotMs: 50,
        maxNumSeqs: 128,
      },
      { gpuCount: 4, enablePrefixCaching: true, enableChunkedPrefill: true },
      profiles,
    );
    expect(plan.candidates.find((c) => c.tp === 2)?.calibrated).toBe(true);
    expect(plan.candidates.find((c) => c.tp === 4)?.calibrated).toBe(false);
  });

  it('supports newly added 2025-2026 models and GPUs in planning and simulation', () => {
    for (const modelId of ['qwen3-8b', 'qwen3-32b', 'qwen3-30b-a3b', 'qwen3-235b-a22b', 'deepseek-r1']) {
      const hw = makeHw({
        model: findModel(modelId),
        gpu: findGpu(modelId === 'deepseek-r1' ? 'b200-sxm' : 'h200-sxm'),
        quant: findQuant('fp8'),
      });
      const res = planDeployment(
        hw,
        {
          avgInputTokens: 1024,
          avgOutputTokens: 256,
          sharedPrefixTokens: 0,
          targetQps: 2,
          sloTtftMs: 2000,
          sloTpotMs: 80,
          maxNumSeqs: 64,
        },
        { gpuCount: 8, enablePrefixCaching: true, enableChunkedPrefill: true },
      );
      expect(res.candidates.length).toBeGreaterThan(0);
      expect(Number.isFinite(res.candidates[0].tpotMsAtOptimalBatch)).toBe(true);
    }
    for (const gpuId of ['b200-sxm', 'rtx5090', 'ascend-910b2', 'mi300x']) {
      expect(findGpu(gpuId).id).toBe(gpuId);
      expect(findGpu(gpuId).sourceUrl).toBeTruthy();
    }
  });
});
