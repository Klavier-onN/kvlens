import type { GpuSpec, ModelSpec, WeightQuantSpec } from '../data/hardware';

export interface HardwareConfig {
  model: ModelSpec;
  gpu: GpuSpec;
  quant: WeightQuantSpec;
  kvBytes: number;
  gpuMemoryUtilization: number;
  activationOverheadGiB: number;
  bwEfficiency: number;
  mfu: number;
  maxModelLen: number;
}

export interface WorkloadConfig {
  avgInputTokens: number;
  avgOutputTokens: number;
  sharedPrefixTokens: number;
  targetQps: number;
  sloTtftMs: number;
  sloTpotMs: number;
  maxNumSeqs: number;
}

export interface PlannerOptions {
  gpuCount: number;
  enablePrefixCaching: boolean;
  enableChunkedPrefill: boolean;
}

export type WarningCode =
  | 'fp8-unsupported'
  | 'kv-head-divisibility'
  | 'cross-node-tp'
  | 'consumer-p2p'
  | 'max-context-too-small'
  | 'no-kv-space'
  | 'native-fp8-hint'
  | 'tp-replicates-kv'
  | 'max-model-len-exceeds-card';

export interface PlanWarning {
  code: WarningCode;
  param?: number;
}

export interface TpCandidatePlan {
  tp: number;
  replicas: number;
  totalGpus: number;
  fits: boolean;
  warnings: PlanWarning[];

  weightsTotalGiB: number;
  weightsPerGpuGiB: number;
  gpuTotalGiB: number;
  gpuBudgetGiB: number;
  nonKvPerGpuGiB: number;
  kvPoolPerGpuGiB: number;
  memoryUsedRatio: number;

  kvBytesPerTokenFull: number;
  kvBytesPerGpuToken: number;
  kvHeadsPerGpu: number;
  tokensPerReplica: number;
  maxConcurrentSteady: number;
  maxConcurrentPeak: number;
  residentContextTokens: number;
  peakContextTokens: number;
  suggestedMaxNumSeqs: number;

  optimalBatch: number;
  tpotSloAchievable: boolean;
  tpotMsAtOptimalBatch: number;
  decodeTokensPerSecPerReplica: number;
  prefillTokensPerSecPerReplica: number;
  cacheHitRatio: number;

  engineMsPerRequest: number;
  prefillServiceMs: number;
  rhoAtTargetQps: number;
  estTtftMsAtTargetQps: number;
  maxSustainableQpsPerReplica: number;
  poolMaxQps: number;
  poolMaxOutputTokensPerSec: number;
  tpotUnderLoadMs: number;
  calibrated: boolean;

  gpusNeededForTargetQps: number;
  meetsTargetOnPool: boolean;
  sloPass: boolean;
}

export interface PlannerResult {
  candidates: TpCandidatePlan[];
  recommended: TpCandidatePlan | null;
  minTpForMemory: number | null;
}

export interface LaunchCommands {
  vllm: string;
  sglang: string;
}

export interface BenchSummaryStats {
  mean: number;
  p50: number;
  p90: number;
  p95: number;
  p99: number;
  min: number;
  max: number;
}

export type BenchMode = 'closed-loop' | 'open-loop';

export interface BenchLevelResult {
  /** Closed-loop concurrency, or peak observed in-flight requests for open-loop levels. */
  concurrency: number;
  mode?: BenchMode;
  offeredQps?: number;
  requests: number;
  errors: number;
  completionTokensTotal?: number;
  reasoningTokensTotal?: number;
  durationSec: number;
  rps: number;
  outputTokensPerSec: number;
  /** Answer TTFT in v2 (first non-empty content token); first-token TTFT in v1. */
  ttftMs: BenchSummaryStats;
  /** First generated token TTFT including reasoning (v2; optional for v1). */
  ttftFirstMs?: BenchSummaryStats;
  reasoningTokens?: BenchSummaryStats;
  answerTokens?: BenchSummaryStats;
  tpotMs: BenchSummaryStats;
  itlMs: BenchSummaryStats;
  e2eMs: BenchSummaryStats;
  topErrors?: { message: string; count: number }[];
  avgPromptTokensMeasured?: number | null;
  tokenCountUsageRatio?: number;
}

export interface BenchmarkReport {
  schema: 'kvlens.benchmark/v1' | 'kvlens.benchmark/v2';
  createdAt: string;
  endpoint: string;
  model: string;
  hardwareNote?: string;
  synthetic?: boolean;
  config: {
    mode?: BenchMode;
    concurrencyLevels: number[];
    qpsLevels?: number[];
    requestsPerLevel: number;
    inputTokens: number;
    outputTokens: number;
    sharedPrefixTokens?: number;
    temperature: number;
  };
  levels: BenchLevelResult[];
  metadata?: Record<string, unknown>;
}

export interface CalibrationProfile {
  fingerprint: string;
  modelId: string;
  gpuId: string;
  quantId: string;
  kvBytes: number;
  tp: number;
  bwEfficiency: number;
  mfu: number;
  mode: BenchMode;
  sourceCreatedAt?: string;
  updatedAt: string;
}

export type CalibrationProfilesMap = Record<string, CalibrationProfile>;
