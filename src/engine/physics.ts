import type { GpuSpec, ModelSpec, WeightQuantSpec } from '../data/hardware';
import { GB, getFlopsPerPrefillToken, getKvBytesPerGpuToken, getWeightsPerGpuBytes } from './memory';
import type { HardwareConfig } from './types';

/**
 * Shared forward-pass physics used by both the capacity planner and the discrete-event simulator.
 * Eliminates divergent empirical multipliers by modeling:
 *  - Roofline HBM bandwidth vs tensor compute per forward pass (weights read once per pass),
 *  - Ring AllReduce alpha-beta cost: ringSteps * alpha + (2*(tp-1)/tp) * bytes / linkBandwidth,
 *  - Chunked prefill as real token-budget passes instead of an ad-hoc time discount.
 */

export const DEFAULT_TOKEN_BUDGET = 2048;
export const FORWARD_PASS_OVERHEAD_MS = 1.2;
export const NVLINK_RING_STEP_ALPHA_MS = 0.0015;
export const NON_NVLINK_RING_STEP_ALPHA_MS = 0.005;

export function getEffectivePrefillFlopsPerSec(
  _model: ModelSpec,
  gpu: GpuSpec,
  quant: WeightQuantSpec,
  hw: HardwareConfig,
  tp: number,
): number {
  const multiplier = quant.requiresFp8TensorCore && !gpu.supportsFp8 ? 1 : quant.computeRateMultiplier;
  return tp * gpu.bf16Tflops * 1e12 * multiplier * hw.mfu;
}

export function getMoeWeightTouchFraction(model: ModelSpec, batchTokens: number): number {
  if (!model.isMoe) return 1;
  const activeRatio = model.activeParamsB / model.paramsB;
  return activeRatio + (1 - activeRatio) * (1 - Math.exp(-Math.max(1, batchTokens) / 16));
}

/**
 * Ring AllReduce alpha-beta model across 2 AllReduces per transformer layer
 * (attention output projection + MLP down projection row-parallel outputs).
 */
export function estimateTpCommMs(
  model: ModelSpec,
  gpu: GpuSpec,
  tp: number,
  batchTokens: number,
): number {
  if (tp <= 1 || batchTokens <= 0) return 0;
  const ringSteps = 2 * (tp - 1);
  const alphaMs = gpu.nvlink ? NVLINK_RING_STEP_ALPHA_MS : NON_NVLINK_RING_STEP_ALPHA_MS;
  const messageBytes = Math.max(1, batchTokens) * model.hiddenSize * 2;
  const ringBandwidthBytes = ((2 * (tp - 1)) / tp) * messageBytes;
  const linkBandwidthBytesPerSec = Math.max(1, gpu.interconnectGBs) * GB;
  const perAllReduceMs =
    ringSteps * alphaMs + (ringBandwidthBytes / linkBandwidthBytesPerSec) * 1000;
  const allReducesPerForward = 2 * model.layers;
  return allReducesPerForward * perAllReduceMs;
}

export interface ForwardPassWork {
  /** Prompt chunks computed this pass with context position before this chunk. */
  prefillChunks: { tokens: number; contextStart: number }[];
  /** Context tokens read per decode sequence emitting one token in this pass. */
  decodeContexts: number[];
}

interface PassAggregate {
  prefillTokens: number;
  prefillFlops: number;
  prefillKvBytes: number;
  decodeCount: number;
  decodeFlops: number;
  decodeKvBytes: number;
}

function aggregateWork(
  model: ModelSpec,
  kvBytesPerGpuToken: number,
  prefillChunks: { tokens: number; contextStart: number }[],
  decodeContexts: number[],
): PassAggregate {
  let prefillTokens = 0;
  let prefillFlops = 0;
  let prefillKvBytes = 0;
  for (const chunk of prefillChunks) {
    if (chunk.tokens <= 0) continue;
    prefillTokens += chunk.tokens;
    const meanCtx = Math.max(64, chunk.contextStart + chunk.tokens * 0.5);
    prefillFlops += chunk.tokens * getFlopsPerPrefillToken(model, meanCtx);
    // FlashAttention streams prefix KV once per chunk and writes new KV for chunk tokens.
    prefillKvBytes += (chunk.contextStart + chunk.tokens) * kvBytesPerGpuToken;
  }

  let decodeFlops = 0;
  let decodeKvBytes = 0;
  for (const ctx of decodeContexts) {
    decodeFlops += getFlopsPerPrefillToken(model, Math.max(64, ctx));
    decodeKvBytes += Math.max(1, ctx) * kvBytesPerGpuToken;
  }

  return {
    prefillTokens,
    prefillFlops,
    prefillKvBytes,
    decodeCount: decodeContexts.length,
    decodeFlops,
    decodeKvBytes,
  };
}

function runForwardPassMs(
  model: ModelSpec,
  gpu: GpuSpec,
  quant: WeightQuantSpec,
  hw: HardwareConfig,
  tp: number,
  agg: PassAggregate,
): number {
  const totalTokens = agg.prefillTokens + agg.decodeCount;
  if (totalTokens <= 0) return 0;

  const weightBytesPerGpu =
    getWeightsPerGpuBytes(model, quant, tp) * getMoeWeightTouchFraction(model, totalTokens);
  const kvBytesPerGpu = agg.prefillKvBytes + agg.decodeKvBytes;
  const effBandwidthBytesPerSec = gpu.bandwidthGBs * GB * hw.bwEfficiency;
  const memMs = ((weightBytesPerGpu + kvBytesPerGpu) / effBandwidthBytesPerSec) * 1000;

  const totalFlops = agg.prefillFlops + agg.decodeFlops;
  const effFlops = getEffectivePrefillFlopsPerSec(model, gpu, quant, hw, tp);
  const computeMs = (totalFlops / effFlops) * 1000;

  const bodyMs = Math.max(memMs, computeMs);
  const commMs = estimateTpCommMs(model, gpu, tp, totalTokens);
  return bodyMs + commMs + FORWARD_PASS_OVERHEAD_MS;
}

/**
 * Estimate duration of one engine scheduling iteration.
 * When separatePrefillPass is true and both prefill and decode work exist, they execute as two
 * sequential forward passes (prefill-priority non-chunked engines). Otherwise they share one
 * mixed forward pass where weights are read once and compute/memory overlap via Roofline max().
 */
export function estimateForwardPassMs(
  model: ModelSpec,
  gpu: GpuSpec,
  quant: WeightQuantSpec,
  hw: HardwareConfig,
  tp: number,
  work: ForwardPassWork,
  options?: { separatePrefillPass?: boolean },
): number {
  const kvBytesPerGpuToken = getKvBytesPerGpuToken(model, hw.kvBytes, tp);
  const hasPrefill = work.prefillChunks.some((c) => c.tokens > 0);
  const hasDecode = work.decodeContexts.length > 0;

  if (options?.separatePrefillPass && hasPrefill && hasDecode) {
    const prefillOnly = aggregateWork(model, kvBytesPerGpuToken, work.prefillChunks, []);
    const decodeOnly = aggregateWork(model, kvBytesPerGpuToken, [], work.decodeContexts);
    return (
      runForwardPassMs(model, gpu, quant, hw, tp, prefillOnly) +
      runForwardPassMs(model, gpu, quant, hw, tp, decodeOnly)
    );
  }

  return runForwardPassMs(
    model,
    gpu,
    quant,
    hw,
    tp,
    aggregateWork(model, kvBytesPerGpuToken, work.prefillChunks, work.decodeContexts),
  );
}

/** Zero-allocation decode step estimate for planner batch sweeps. */
export function estimateDecodePassMs(
  model: ModelSpec,
  gpu: GpuSpec,
  quant: WeightQuantSpec,
  hw: HardwareConfig,
  tp: number,
  batch: number,
  residentContextTokens: number,
): number {
  const b = Math.max(1, batch);
  const ctx = Math.max(1, residentContextTokens);
  const kvBytesPerGpuToken = getKvBytesPerGpuToken(model, hw.kvBytes, tp);
  const decodeFlops = b * getFlopsPerPrefillToken(model, Math.max(64, ctx));
  const decodeKvBytes = b * ctx * kvBytesPerGpuToken;
  return runForwardPassMs(model, gpu, quant, hw, tp, {
    prefillTokens: 0,
    prefillFlops: 0,
    prefillKvBytes: 0,
    decodeCount: b,
    decodeFlops,
    decodeKvBytes,
  });
}

/**
 * Prefill service time for uncached input tokens.
 * Chunked prefill splits work into maxNumBatchedTokens-sized forward passes (each paying
 * pass overhead and token-count AllReduce communication); non-chunked runs one monolithic pass.
 */
export function estimatePrefillServiceMs(
  model: ModelSpec,
  gpu: GpuSpec,
  quant: WeightQuantSpec,
  hw: HardwareConfig,
  tp: number,
  uncachedTokens: number,
  enableChunkedPrefill: boolean,
  tokenBudget: number = DEFAULT_TOKEN_BUDGET,
  cachedPrefixTokens = 0,
): number {
  const total = Math.max(1, Math.round(uncachedTokens));
  const kvBytesPerGpuToken = getKvBytesPerGpuToken(model, hw.kvBytes, tp);
  if (!enableChunkedPrefill) {
    return runForwardPassMs(
      model,
      gpu,
      quant,
      hw,
      tp,
      aggregateWork(
        model,
        kvBytesPerGpuToken,
        [{ tokens: total, contextStart: cachedPrefixTokens }],
        [],
      ),
    );
  }

  const budget = Math.max(16, Math.round(tokenBudget));
  let elapsedMs = 0;
  let done = 0;
  while (done < total) {
    const tokens = Math.min(budget, total - done);
    elapsedMs += runForwardPassMs(
      model,
      gpu,
      quant,
      hw,
      tp,
      aggregateWork(
        model,
        kvBytesPerGpuToken,
        [{ tokens, contextStart: cachedPrefixTokens + done }],
        [],
      ),
    );
    done += tokens;
  }
  return elapsedMs;
}
