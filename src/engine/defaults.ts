import { findGpu, findModel, findQuant } from '../data/hardware';
import type { PlannerOptions, WorkloadConfig } from './types';
import type { HardwareConfig } from './types';
import type { SimulatorConfig } from './simulator';

export const DEFAULT_BW_EFFICIENCY = 0.72;
export const DEFAULT_MFU = 0.45;

export const DEFAULT_HARDWARE: HardwareConfig = {
  model: findModel('qwen2.5-32b'),
  gpu: findGpu('l40s'),
  quant: findQuant('fp8'),
  kvBytes: 2,
  gpuMemoryUtilization: 0.9,
  activationOverheadGiB: 2.5,
  bwEfficiency: DEFAULT_BW_EFFICIENCY,
  mfu: DEFAULT_MFU,
  maxModelLen: 16384,
};

export const DEFAULT_WORKLOAD: WorkloadConfig = {
  avgInputTokens: 1024,
  avgOutputTokens: 256,
  sharedPrefixTokens: 512,
  targetQps: 6,
  sloTtftMs: 800,
  sloTpotMs: 50,
  maxNumSeqs: 128,
};

export const DEFAULT_PLANNER_OPTIONS: PlannerOptions = {
  gpuCount: 4,
  enablePrefixCaching: true,
  enableChunkedPrefill: true,
};

export type SimulatorOptions = Omit<SimulatorConfig, 'hardware'>;

export const DEFAULT_SIM_OPTIONS: SimulatorOptions = {
  tp: 2,
  arrivalRate: 2.5,
  avgInputTokens: 1024,
  avgOutputTokens: 256,
  sharedPrefixTokens: 512,
  templates: 2,
  maxNumSeqs: 128,
  maxNumBatchedTokens: 2048,
  enableChunkedPrefill: true,
  enablePrefixCaching: true,
  enablePreemption: true,
  trafficPattern: 'poisson',
  seed: 42,
};
