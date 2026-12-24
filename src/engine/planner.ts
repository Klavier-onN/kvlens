import type { GpuSpec, ModelSpec, WeightQuantSpec } from '../data/hardware';
import {
  GB,
  canTpDivideKvHeads,
  getKvBytesPerGpuToken,
  getKvBytesPerTokenFull,
  getKvHeadsPerGpu,
  getKvPoolTokensPerReplica,
  getWeightsPerGpuBytes,
  getWeightsTotalBytes,
  bytesToGiB,
  gpuTotalBytes,
  gibToBytes,
  getFlopsPerPrefillToken,
} from './memory';
import type {
  HardwareConfig,
  LaunchCommands,
  PlanWarning,
  PlannerOptions,
  PlannerResult,
  TpCandidatePlan,
  WorkloadConfig,
} from './types';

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

export function estimateDecodeStepMs(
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
  const effBandwidthBytesPerSec = gpu.bandwidthGBs * GB * hw.bwEfficiency;

  let weightBytesReadPerGpu = getWeightsPerGpuBytes(model, quant, tp);
  if (model.isMoe) {
    // At batch 1 mainly active experts are read; expert touch ratio rises with batch size.
    const activeRatio = model.activeParamsB / model.paramsB;
    const touchFraction = activeRatio + (1 - activeRatio) * (1 - Math.exp(-b / 16));
    weightBytesReadPerGpu *= touchFraction;
  }

  const kvBytesReadPerGpu = b * ctx * getKvBytesPerGpuToken(model, hw.kvBytes, tp);
  const memMs = ((weightBytesReadPerGpu + kvBytesReadPerGpu) / effBandwidthBytesPerSec) * 1000;

  const effFlops = getEffectivePrefillFlopsPerSec(model, gpu, quant, hw, tp);
  const computeMs = ((2 * model.activeParamsB * GB * b) / effFlops) * 1000;

  const commMs = tp <= 1 ? 0 : estimateTpCommMs(model, gpu, tp, b);
  const overheadMs = 1.1;
  return Math.max(memMs, computeMs) + overheadMs + commMs;
}

function estimateTpCommMs(model: ModelSpec, gpu: GpuSpec, tp: number, batch: number): number {
  const allReduceBytesPerGpu = 2 * 2 * Math.max(1, batch) * model.hiddenSize * 2 * model.layers;
  const linkBandwidth = Math.max(1, gpu.interconnectGBs) * GB;
  const transferMs = (allReduceBytesPerGpu / linkBandwidth) * 1000 * 0.15;
  const collectiveLatencyMs = (tp <= 1 ? 0 : Math.log2(tp) * model.layers * (gpu.nvlink ? 0.0012 : 0.004));
  return transferMs + collectiveLatencyMs;
}

function getCacheHitRatio(
  _model: ModelSpec,
  workload: WorkloadConfig,
  options: PlannerOptions,
): number {
  if (!options.enablePrefixCaching) return 0;
  const prefix = Math.min(workload.sharedPrefixTokens, workload.avgInputTokens);
  return Math.min(0.98, (prefix / Math.max(1, workload.avgInputTokens)) * 0.97);
}

export function computeCandidatePlan(
  hw: HardwareConfig,
  workload: WorkloadConfig,
  options: PlannerOptions,
  tp: number,
): TpCandidatePlan {
  const { model, gpu, quant } = hw;
  const replicas = Math.max(0, Math.floor(options.gpuCount / tp));
  const totalGpus = replicas * tp;
  const warnings: PlanWarning[] = [];

  const gpuTotalB = gpuTotalBytes(gpu.memoryGB);
  const gpuBudgetB = gpuTotalB * hw.gpuMemoryUtilization;
  const weightsPerGpuB = getWeightsPerGpuBytes(model, quant, tp);
  const nonKvPerGpuB = weightsPerGpuB + gibToBytes(hw.activationOverheadGiB);
  const kvPoolPerGpuB = Math.max(0, gpuBudgetB - nonKvPerGpuB);

  const kvBytesPerTokenFull = getKvBytesPerTokenFull(model, hw.kvBytes);
  const kvBytesPerGpuToken = getKvBytesPerGpuToken(model, hw.kvBytes, tp);
  const kvHeadsPerGpu = getKvHeadsPerGpu(model, tp);
  const tokensPerReplica = getKvPoolTokensPerReplica(hw, tp);

  const residentContextTokens = Math.min(
    hw.maxModelLen,
    workload.avgInputTokens + workload.avgOutputTokens * 0.5,
  );
  const peakContextTokens = Math.min(
    hw.maxModelLen,
    workload.avgInputTokens + workload.avgOutputTokens,
  );

  if (workload.avgInputTokens + 1 > hw.maxModelLen) {
    warnings.push({ code: 'max-context-too-small' });
  }
  if (hw.maxModelLen > model.maxContext) {
    warnings.push({ code: 'max-model-len-exceeds-card', param: model.maxContext });
  }
  if (quant.requiresFp8TensorCore && !gpu.supportsFp8) {
    warnings.push({ code: 'fp8-unsupported' });
  }
  if (!canTpDivideKvHeads(model, tp)) {
    warnings.push({ code: 'kv-head-divisibility' });
  }
  if (model.architecture !== 'mla' && tp > model.kvHeads) {
    warnings.push({ code: 'tp-replicates-kv' });
  }
  if (tp > gpu.maxPerNode) {
    warnings.push({ code: 'cross-node-tp', param: Math.ceil(tp / gpu.maxPerNode) });
  }
  if (!gpu.nvlink && tp > 1 && gpu.noteKey === 'consumerP2P') {
    warnings.push({ code: 'consumer-p2p' });
  }
  if (model.nativeFp8 && quant.id === 'bf16') {
    warnings.push({ code: 'native-fp8-hint' });
  }

  const rawConcurrentSteady = Math.floor(tokensPerReplica / Math.max(1, residentContextTokens));
  const rawConcurrentPeak = Math.floor(tokensPerReplica / Math.max(1, peakContextTokens));
  const maxConcurrentSteady = Math.max(0, Math.min(workload.maxNumSeqs, rawConcurrentSteady));
  const maxConcurrentPeak = Math.max(0, Math.min(workload.maxNumSeqs, rawConcurrentPeak));

  const suggestedMaxNumSeqs = Math.max(1, Math.min(workload.maxNumSeqs, maxConcurrentSteady));

  // Find the largest batch size that still satisfies the TPOT SLO (up to KV capacity).
  let optimalBatch = 0;
  let tpotAtOptimal = 0;
  const maxBatchToSearch = Math.min(maxConcurrentSteady, 1024);
  for (let b = 1; b <= maxBatchToSearch; b += 1) {
    const stepMs = estimateDecodeStepMs(model, gpu, quant, hw, tp, b, residentContextTokens);
    if (stepMs <= workload.sloTpotMs || b === 1) {
      optimalBatch = b;
      tpotAtOptimal = stepMs;
    }
    if (stepMs > workload.sloTpotMs && b >= optimalBatch) {
      // Monotonic after crossover in roofline model; break once past SLO after at least one batch.
      break;
    }
  }
  if (optimalBatch === 0 && maxBatchToSearch >= 1) {
    optimalBatch = 1;
    tpotAtOptimal = estimateDecodeStepMs(model, gpu, quant, hw, tp, 1, residentContextTokens);
  }

  const tpotSloAchievable =
    maxConcurrentSteady >= 1 &&
    estimateDecodeStepMs(model, gpu, quant, hw, tp, 1, residentContextTokens) <= workload.sloTpotMs;

  const cacheHitRatio = getCacheHitRatio(model, workload, options);
  const uncachedInputTokens = Math.max(
    16,
    workload.avgInputTokens * (1 - cacheHitRatio),
  );
  const effPrefillFlops = getEffectivePrefillFlopsPerSec(model, gpu, quant, hw, tp);
  const prefillComputeMs =
    (uncachedInputTokens * getFlopsPerPrefillToken(model, uncachedInputTokens)) / effPrefillFlops * 1000;
  const prefillCommMs = tp <= 1 ? 0 : estimateTpCommMs(model, gpu, tp, Math.max(1, Math.round(uncachedInputTokens / 16))) * 2;
  const prefillServiceMs = prefillComputeMs + prefillCommMs + 6;
  const prefillTokensPerSecPerReplica = (uncachedInputTokens / prefillServiceMs) * 1000;

  // Engine-seconds consumed per request at the rated decode batch.
  const decodeStepMs = tpotAtOptimal || estimateDecodeStepMs(model, gpu, quant, hw, tp, 1, residentContextTokens);
  const decodeEngineMsPerRequest =
    (workload.avgOutputTokens * decodeStepMs) / Math.max(1, optimalBatch);
  const engineMsPerRequest = prefillServiceMs + decodeEngineMsPerRequest;

  // Keep 20% headroom for Poisson burstiness when defining sustainable capacity.
  const maxSustainableQpsPerReplica = engineMsPerRequest > 0 ? (0.8 * 1000) / engineMsPerRequest : 0;
  const lambdaPerReplica = workload.targetQps / Math.max(1, replicas);
  const rhoAtTargetQps = (lambdaPerReplica * engineMsPerRequest) / 1000;
  const estTtftMsAtTargetQps =
    rhoAtTargetQps >= 1 ? Infinity : prefillServiceMs / (1 - rhoAtTargetQps);

  const decodeTokensPerSecPerReplica = optimalBatch > 0 ? (optimalBatch * 1000) / decodeStepMs : 0;
  const poolMaxQps = maxSustainableQpsPerReplica * replicas;
  const poolMaxOutputTokensPerSec = decodeTokensPerSecPerReplica * replicas;
  const gpusPerReplicaThatMeetsQps =
    maxSustainableQpsPerReplica > 0 ? Math.ceil(workload.targetQps / maxSustainableQpsPerReplica) : Infinity;
  const gpusNeededForTargetQps = Number.isFinite(gpusPerReplicaThatMeetsQps)
    ? gpusPerReplicaThatMeetsQps * tp
    : Infinity;

  const memoryFits =
    replicas >= 1 &&
    weightsPerGpuB < gpuBudgetB &&
    tokensPerReplica > 0 &&
    kvPoolPerGpuB > 0 &&
    quantRequiresSupportedGpu(quant, gpu);
  const noFatalMemoryWarning = tokensPerReplica >= peakContextTokens || maxConcurrentPeak >= 1;
  const fits = memoryFits && noFatalMemoryWarning;

  const meetsTargetOnPool =
    fits &&
    maxSustainableQpsPerReplica * replicas >= workload.targetQps &&
    estTtftMsAtTargetQps <= workload.sloTtftMs;

  const sloPass =
    fits &&
    tpotSloAchievable &&
    rhoAtTargetQps < 0.8 &&
    estTtftMsAtTargetQps <= workload.sloTtftMs;

  return {
    tp,
    replicas,
    totalGpus,
    fits,
    warnings,
    weightsTotalGiB: bytesToGiB(getWeightsTotalBytes(model, quant)),
    weightsPerGpuGiB: bytesToGiB(weightsPerGpuB),
    gpuTotalGiB: bytesToGiB(gpuTotalB),
    gpuBudgetGiB: bytesToGiB(gpuBudgetB),
    nonKvPerGpuGiB: bytesToGiB(nonKvPerGpuB),
    kvPoolPerGpuGiB: bytesToGiB(kvPoolPerGpuB),
    memoryUsedRatio: Math.min(1, nonKvPerGpuB / Math.max(1, gpuTotalB)),
    kvBytesPerTokenFull,
    kvBytesPerGpuToken,
    kvHeadsPerGpu,
    tokensPerReplica,
    maxConcurrentSteady,
    maxConcurrentPeak,
    residentContextTokens,
    peakContextTokens,
    suggestedMaxNumSeqs,
    optimalBatch,
    tpotSloAchievable,
    tpotMsAtOptimalBatch: tpotAtOptimal,
    decodeTokensPerSecPerReplica,
    prefillTokensPerSecPerReplica,
    cacheHitRatio,
    engineMsPerRequest,
    prefillServiceMs,
    rhoAtTargetQps,
    estTtftMsAtTargetQps,
    maxSustainableQpsPerReplica,
    poolMaxQps,
    poolMaxOutputTokensPerSec,
    gpusNeededForTargetQps,
    meetsTargetOnPool,
    sloPass,
  };
}

function quantRequiresSupportedGpu(quant: WeightQuantSpec, gpu: GpuSpec): boolean {
  return !(quant.requiresFp8TensorCore && !gpu.supportsFp8);
}

export function planDeployment(
  hw: HardwareConfig,
  workload: WorkloadConfig,
  options: PlannerOptions,
): PlannerResult {
  const maxPower = Math.min(64, Math.max(1, Math.pow(2, Math.floor(Math.log2(Math.max(1, options.gpuCount))))));
  const tpSet = new Set<number>([1, 2, 4, 8, 16, 32, 64].filter((tp) => tp <= maxPower && tp <= options.gpuCount));
  // Always include kvHeads or small divisors when they fall between powers of two (e.g. 6, 12).
  for (const tp of [3, 6, 12, 24]) {
    if (tp <= options.gpuCount && options.gpuCount % tp === 0) tpSet.add(tp);
  }
  const tpList = [...tpSet].sort((a, b) => a - b);
  const candidates = tpList.map((tp) => computeCandidatePlan(hw, workload, options, tp));

  const recommended = pickRecommended(candidates);

  let minTpForMemory: number | null = null;
  for (const tp of [1, 2, 3, 4, 6, 8, 12, 16, 32, 64]) {
    const plan = computeCandidatePlan(hw, workload, { ...options, gpuCount: tp }, tp);
    if (plan.fits) {
      minTpForMemory = tp;
      break;
    }
  }

  return { candidates, recommended, minTpForMemory };
}

function pickRecommended(candidates: TpCandidatePlan[]): TpCandidatePlan | null {
  const viable = candidates.filter((c) => c.fits && c.tpotSloAchievable);
  if (viable.length === 0) return null;

  const score = (c: TpCandidatePlan): number => {
    const hasCrossNode = c.warnings.some((w) => w.code === 'cross-node-tp') ? 1 : 0;
    const hasP2P = c.warnings.some((w) => w.code === 'consumer-p2p') ? 1 : 0;
    // Prioritize meeting the requested target QPS on the pool, then SLO compliance,
    // then throughput efficiency per GPU (favor smaller TP groups when throughput is sufficient).
    const targetPenalty = c.meetsTargetOnPool ? 0 : 2;
    const sloPenalty = c.sloPass ? 0 : 1;
    const warningPenalty = (hasCrossNode + hasP2P) * 0.35;
    const qpsPerGpu = c.poolMaxQps / Math.max(1, c.totalGpus);
    const efficiencyScore = Math.min(50, qpsPerGpu * 4);
    return -(targetPenalty + sloPenalty + warningPenalty) * 100 + efficiencyScore - c.tp * 0.05;
  };

  return [...viable].sort((a, b) => score(b) - score(a))[0] ?? null;
}

export function buildLaunchCommands(
  model: ModelSpec,
  quant: WeightQuantSpec,
  hw: HardwareConfig,
  candidate: Pick<TpCandidatePlan, 'tp' | 'suggestedMaxNumSeqs'>,
  options: PlannerOptions,
  servedModelName = 'kvlens-model',
  modelRepoOverride?: string,
): LaunchCommands {
  const repo = modelRepoOverride?.trim() || model.hfRepo;
  const tp = candidate.tp;
  const maxNumSeqs = candidate.suggestedMaxNumSeqs;
  const maxModelLen = Math.min(hw.maxModelLen, model.maxContext);
  const quantArgVllm = quant.vllmQuantFlag && !(quant.id === 'fp8' && model.nativeFp8)
    ? `--quantization ${quant.vllmQuantFlag}`
    : null;
  const quantArgSglang = quant.sglangQuantFlag && !(quant.id === 'fp8' && model.nativeFp8)
    ? `--quantization ${quant.sglangQuantFlag}`
    : null;
  const kvDtypeVllm = hw.kvBytes === 1 ? '--kv-cache-dtype fp8' : null;
  const kvDtypeSglang = hw.kvBytes === 1 ? '--kv-cache-dtype fp8_e4m3' : null;

  const vllmLines = [
    `vllm serve ${repo}`,
    `  --served-model-name ${servedModelName}`,
    `  --tensor-parallel-size ${tp}`,
    `  --gpu-memory-utilization ${hw.gpuMemoryUtilization.toFixed(2)}`,
    `  --max-model-len ${maxModelLen}`,
    `  --max-num-seqs ${maxNumSeqs}`,
    options.enableChunkedPrefill ? '  --enable-chunked-prefill' : null,
    options.enablePrefixCaching ? '  --enable-prefix-caching' : null,
    quantArgVllm ? `  ${quantArgVllm}` : null,
    kvDtypeVllm ? `  ${kvDtypeVllm}` : null,
  ].filter((line): line is string => Boolean(line));

  const sglangLines = [
    'python -m sglang.launch_server',
    `  --model-path ${repo}`,
    `  --served-model-name ${servedModelName}`,
    `  --tp ${tp}`,
    `  --mem-fraction-static ${Math.min(0.92, hw.gpuMemoryUtilization - 0.02).toFixed(2)}`,
    `  --context-length ${maxModelLen}`,
    `  --max-running-requests ${maxNumSeqs}`,
    options.enablePrefixCaching ? null : '  --disable-radix-cache',
    quantArgSglang ? `  ${quantArgSglang}` : null,
    kvDtypeSglang ? `  ${kvDtypeSglang}` : null,
  ].filter((line): line is string => Boolean(line));

  return {
    vllm: vllmLines.map((line, i) => (i < vllmLines.length - 1 ? `${line} \\` : line)).join('\n'),
    sglang: sglangLines.map((line, i) => (i < sglangLines.length - 1 ? `${line} \\` : line)).join('\n'),
  };
}
