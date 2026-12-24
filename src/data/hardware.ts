export type KvArchitecture = 'gqa' | 'mha' | 'mla';

export interface ModelSpec {
  id: string;
  label: string;
  hfRepo: string;
  paramsB: number;
  activeParamsB: number;
  isMoe: boolean;
  nativeFp8: boolean;
  architecture: KvArchitecture;
  layers: number;
  hiddenSize: number;
  attnHeads: number;
  kvHeads: number;
  headDim: number;
  kvLoraRank?: number;
  qkRopeHeadDim?: number;
  maxContext: number;
  sourceUrl: string;
}

export interface GpuSpec {
  id: string;
  label: string;
  vendor: 'NVIDIA';
  memoryGB: number;
  bandwidthGBs: number;
  bf16Tflops: number;
  supportsFp8: boolean;
  nvlink: boolean;
  interconnectGBs: number;
  maxPerNode: number;
  noteKey?: 'consumerP2P' | 'exportH20';
}

export interface WeightQuantSpec {
  id: 'bf16' | 'fp8' | 'int8' | 'int4';
  label: string;
  weightBytesPerParam: number;
  computeRateMultiplier: number;
  requiresFp8TensorCore: boolean;
  vllmQuantFlag?: string;
  sglangQuantFlag?: string;
}

export const WEIGHT_QUANTS: WeightQuantSpec[] = [
  {
    id: 'bf16',
    label: 'BF16 / FP16',
    weightBytesPerParam: 2,
    computeRateMultiplier: 1,
    requiresFp8TensorCore: false,
  },
  {
    id: 'fp8',
    label: 'FP8 (W8A8)',
    weightBytesPerParam: 1.04,
    computeRateMultiplier: 1.85,
    requiresFp8TensorCore: true,
    vllmQuantFlag: 'fp8',
    sglangQuantFlag: 'fp8',
  },
  {
    id: 'int8',
    label: 'INT8 (W8A8)',
    weightBytesPerParam: 1.04,
    computeRateMultiplier: 1.7,
    requiresFp8TensorCore: false,
  },
  {
    id: 'int4',
    label: 'INT4 (W4A16)',
    weightBytesPerParam: 0.56,
    computeRateMultiplier: 0.95,
    requiresFp8TensorCore: false,
    vllmQuantFlag: 'awq',
    sglangQuantFlag: 'awq',
  },
];

export const MODELS: ModelSpec[] = [
  {
    id: 'qwen2.5-7b',
    label: 'Qwen2.5-7B-Instruct',
    hfRepo: 'Qwen/Qwen2.5-7B-Instruct',
    paramsB: 7.62,
    activeParamsB: 7.62,
    isMoe: false,
    nativeFp8: false,
    architecture: 'gqa',
    layers: 28,
    hiddenSize: 3584,
    attnHeads: 28,
    kvHeads: 4,
    headDim: 128,
    maxContext: 131072,
    sourceUrl: 'https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json',
  },
  {
    id: 'llama3.1-8b',
    label: 'Llama-3.1-8B-Instruct',
    hfRepo: 'meta-llama/Llama-3.1-8B-Instruct',
    paramsB: 8.03,
    activeParamsB: 8.03,
    isMoe: false,
    nativeFp8: false,
    architecture: 'gqa',
    layers: 32,
    hiddenSize: 4096,
    attnHeads: 32,
    kvHeads: 8,
    headDim: 128,
    maxContext: 131072,
    sourceUrl: 'https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/blob/main/config.json',
  },
  {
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
    sourceUrl: 'https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/blob/main/config.json',
  },
  {
    id: 'r1-distill-32b',
    label: 'DeepSeek-R1-Distill-Qwen-32B',
    hfRepo: 'deepseek-ai/DeepSeek-R1-Distill-Qwen-32B',
    paramsB: 32.8,
    activeParamsB: 32.8,
    isMoe: false,
    nativeFp8: false,
    architecture: 'gqa',
    layers: 64,
    hiddenSize: 5120,
    attnHeads: 40,
    kvHeads: 8,
    headDim: 128,
    maxContext: 131072,
    sourceUrl: 'https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B/blob/main/config.json',
  },
  {
    id: 'qwen2.5-72b',
    label: 'Qwen2.5-72B-Instruct',
    hfRepo: 'Qwen/Qwen2.5-72B-Instruct',
    paramsB: 72.7,
    activeParamsB: 72.7,
    isMoe: false,
    nativeFp8: false,
    architecture: 'gqa',
    layers: 80,
    hiddenSize: 8192,
    attnHeads: 64,
    kvHeads: 8,
    headDim: 128,
    maxContext: 131072,
    sourceUrl: 'https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/config.json',
  },
  {
    id: 'llama3.3-70b',
    label: 'Llama-3.3-70B-Instruct',
    hfRepo: 'meta-llama/Llama-3.3-70B-Instruct',
    paramsB: 70.6,
    activeParamsB: 70.6,
    isMoe: false,
    nativeFp8: false,
    architecture: 'gqa',
    layers: 80,
    hiddenSize: 8192,
    attnHeads: 64,
    kvHeads: 8,
    headDim: 128,
    maxContext: 131072,
    sourceUrl: 'https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct/blob/main/config.json',
  },
  {
    id: 'deepseek-v3',
    label: 'DeepSeek-V3 (671B MoE, MLA)',
    hfRepo: 'deepseek-ai/DeepSeek-V3-0324',
    paramsB: 671,
    activeParamsB: 37,
    isMoe: true,
    nativeFp8: true,
    architecture: 'mla',
    layers: 61,
    hiddenSize: 7168,
    attnHeads: 128,
    kvHeads: 128,
    headDim: 128,
    kvLoraRank: 512,
    qkRopeHeadDim: 64,
    maxContext: 163840,
    sourceUrl: 'https://huggingface.co/deepseek-ai/DeepSeek-V3-0324/blob/main/config.json',
  },
];

export const GPUS: GpuSpec[] = [
  {
    id: 'h100-sxm',
    label: 'H100 SXM · 80 GB',
    vendor: 'NVIDIA',
    memoryGB: 80,
    bandwidthGBs: 3350,
    bf16Tflops: 989,
    supportsFp8: true,
    nvlink: true,
    interconnectGBs: 900,
    maxPerNode: 8,
  },
  {
    id: 'h200-sxm',
    label: 'H200 SXM · 141 GB',
    vendor: 'NVIDIA',
    memoryGB: 141,
    bandwidthGBs: 4800,
    bf16Tflops: 989,
    supportsFp8: true,
    nvlink: true,
    interconnectGBs: 900,
    maxPerNode: 8,
  },
  {
    id: 'h20-96',
    label: 'H20 · 96 GB',
    vendor: 'NVIDIA',
    memoryGB: 96,
    bandwidthGBs: 4000,
    bf16Tflops: 148,
    supportsFp8: true,
    nvlink: true,
    interconnectGBs: 900,
    maxPerNode: 8,
    noteKey: 'exportH20',
  },
  {
    id: 'a100-80',
    label: 'A100 SXM · 80 GB',
    vendor: 'NVIDIA',
    memoryGB: 80,
    bandwidthGBs: 2039,
    bf16Tflops: 312,
    supportsFp8: false,
    nvlink: true,
    interconnectGBs: 600,
    maxPerNode: 8,
  },
  {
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
  {
    id: 'a100-40',
    label: 'A100 · 40 GB',
    vendor: 'NVIDIA',
    memoryGB: 40,
    bandwidthGBs: 1555,
    bf16Tflops: 312,
    supportsFp8: false,
    nvlink: false,
    interconnectGBs: 32,
    maxPerNode: 8,
  },
  {
    id: 'rtx4090',
    label: 'RTX 4090 · 24 GB',
    vendor: 'NVIDIA',
    memoryGB: 24,
    bandwidthGBs: 1008,
    bf16Tflops: 330,
    supportsFp8: true,
    nvlink: false,
    interconnectGBs: 24,
    maxPerNode: 8,
    noteKey: 'consumerP2P',
  },
];

export function findModel(id: string): ModelSpec {
  return MODELS.find((m) => m.id === id) ?? MODELS[0];
}

export function findGpu(id: string): GpuSpec {
  return GPUS.find((g) => g.id === id) ?? GPUS[0];
}

export function findQuant(id: string): WeightQuantSpec {
  return WEIGHT_QUANTS.find((q) => q.id === id) ?? WEIGHT_QUANTS[0];
}
