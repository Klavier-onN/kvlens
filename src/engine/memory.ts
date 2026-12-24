import type { ModelSpec, WeightQuantSpec } from '../data/hardware';
import type { HardwareConfig } from './types';

export const GB = 1e9;
export const GIB = 1024 ** 3;

export function bytesToGiB(bytes: number): number {
  return bytes / GIB;
}

export function gibToBytes(gib: number): number {
  return gib * GIB;
}

export function gpuTotalBytes(gpuMemoryGB: number): number {
  // Vendors market GPU memory in decimal GB (80 GB H100 = 74.5 GiB).
  return gpuMemoryGB * GB;
}

export function getWeightsTotalBytes(model: ModelSpec, quant: WeightQuantSpec): number {
  return model.paramsB * GB * quant.weightBytesPerParam;
}

export function getWeightsPerGpuBytes(model: ModelSpec, quant: WeightQuantSpec, tp: number): number {
  return getWeightsTotalBytes(model, quant) / Math.max(1, tp);
}

export function getKvElementsPerTokenFull(model: ModelSpec): number {
  if (model.architecture === 'mla') {
    return (model.kvLoraRank ?? 512) + (model.qkRopeHeadDim ?? 64);
  }
  return 2 * model.kvHeads * model.headDim;
}

export function getKvBytesPerTokenFull(model: ModelSpec, kvBytes: number): number {
  return model.layers * getKvElementsPerTokenFull(model) * kvBytes;
}

export function getKvHeadsPerGpu(model: ModelSpec, tp: number): number {
  if (model.architecture === 'mla') return model.kvHeads;
  if (tp <= model.kvHeads) return model.kvHeads / tp;
  return 1;
}

/**
 * Bytes of KV cache stored per token on ONE GPU rank.
 * GQA/MHA: KV heads are sharded across TP ranks (or replicated if tp > kvHeads).
 * MLA: latent KV (kv_lora_rank + rope) is replicated on every TP rank in common engines.
 */
export function getKvBytesPerGpuToken(
  model: ModelSpec,
  kvBytes: number,
  tp: number,
): number {
  if (model.architecture === 'mla') {
    return getKvBytesPerTokenFull(model, kvBytes);
  }
  const localKvHeads = getKvHeadsPerGpu(model, tp);
  return 2 * model.layers * localKvHeads * model.headDim * kvBytes;
}

export function canTpDivideKvHeads(model: ModelSpec, tp: number): boolean {
  if (model.architecture === 'mla') return true;
  return model.kvHeads % tp === 0 || tp % model.kvHeads === 0;
}

export function getKvPoolBytesPerGpu(hw: HardwareConfig, tp: number): number {
  const budgetPerGpu = gpuTotalBytes(hw.gpu.memoryGB) * hw.gpuMemoryUtilization;
  const nonKv = getWeightsPerGpuBytes(hw.model, hw.quant, tp) + gibToBytes(hw.activationOverheadGiB);
  return Math.max(0, budgetPerGpu - nonKv);
}

export function getKvPoolTokensPerReplica(hw: HardwareConfig, tp: number): number {
  const kvBytesPerGpuToken = getKvBytesPerGpuToken(hw.model, hw.kvBytes, tp);
  if (kvBytesPerGpuToken <= 0) return 0;
  return Math.floor(getKvPoolBytesPerGpu(hw, tp) / kvBytesPerGpuToken);
}

export function getFlopsPerPrefillToken(model: ModelSpec, contextTokens: number): number {
  const weightFlops = 2 * model.activeParamsB * GB;
  const attentionFlops = 4 * model.layers * model.hiddenSize * Math.max(64, contextTokens);
  return weightFlops + attentionFlops;
}
