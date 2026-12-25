import {
  GPUS,
  MODELS,
  WEIGHT_QUANTS,
  findGpu,
  findModel,
  findQuant,
  type GpuSpec,
  type ModelSpec,
} from '../data/hardware';
import {
  DEFAULT_HARDWARE,
  DEFAULT_PLANNER_OPTIONS,
  DEFAULT_SIM_OPTIONS,
  DEFAULT_WORKLOAD,
  type SimulatorOptions,
} from './defaults';
import type { HardwareConfig, PlannerOptions, WorkloadConfig } from './types';

export type AppTabId = 'simulator' | 'planner' | 'benchmark';

export interface ShareableAppState {
  tab: AppTabId;
  hw: HardwareConfig;
  workload: WorkloadConfig;
  plannerOptions: PlannerOptions;
  simOptions: SimulatorOptions;
  customModels: ModelSpec[];
  customGpus: GpuSpec[];
}

export function createDefaultShareableState(): ShareableAppState {
  const hw = structuredClone(DEFAULT_HARDWARE);
  hw.model = findModel(DEFAULT_HARDWARE.model.id);
  hw.gpu = findGpu(DEFAULT_HARDWARE.gpu.id);
  hw.quant = findQuant(DEFAULT_HARDWARE.quant.id);
  return {
    tab: 'simulator',
    hw,
    workload: structuredClone(DEFAULT_WORKLOAD),
    plannerOptions: structuredClone(DEFAULT_PLANNER_OPTIONS),
    simOptions: structuredClone(DEFAULT_SIM_OPTIONS),
    customModels: [],
    customGpus: [],
  };
}

function isCustomModel(model: ModelSpec): boolean {
  return model.id.startsWith('custom-') || !MODELS.some((m) => m.id === model.id);
}

function isCustomGpu(gpu: GpuSpec): boolean {
  return gpu.id.startsWith('custom-') || !GPUS.some((g) => g.id === gpu.id);
}

function encodeBase64UrlJson(value: unknown): string {
  const bytes = new TextEncoder().encode(JSON.stringify(value));
  let binary = '';
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function decodeBase64UrlJson(encoded: string): unknown {
  if (!encoded || !/^[A-Za-z0-9_-]+$/.test(encoded)) return null;
  try {
    let base64 = encoded.replace(/-/g, '+').replace(/_/g, '/');
    while (base64.length % 4 !== 0) {
      base64 += '=';
    }
    const binary = atob(base64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    const json = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
    return JSON.parse(json) as unknown;
  } catch {
    return null;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isPositiveNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0;
}

function decodeCustomModel(encoded: string): ModelSpec | null {
  const raw = decodeBase64UrlJson(encoded);
  if (!isRecord(raw)) return null;
  const arch = raw.architecture;
  const valid =
    typeof raw.id === 'string' &&
    raw.id.length > 0 &&
    typeof raw.label === 'string' &&
    isPositiveNumber(raw.layers) &&
    isPositiveNumber(raw.hiddenSize) &&
    isPositiveNumber(raw.kvHeads) &&
    isPositiveNumber(raw.headDim) &&
    isPositiveNumber(raw.paramsB) &&
    isPositiveNumber(raw.activeParamsB) &&
    (arch === 'gqa' || arch === 'mha' || arch === 'mla') &&
    isPositiveNumber(raw.maxContext);
  if (!valid) return null;
  const defaults: ModelSpec = {
    id: raw.id as string,
    label: raw.label as string,
    hfRepo: '',
    paramsB: raw.paramsB as number,
    activeParamsB: raw.activeParamsB as number,
    isMoe: false,
    nativeFp8: false,
    architecture: arch as ModelSpec['architecture'],
    layers: raw.layers as number,
    hiddenSize: raw.hiddenSize as number,
    attnHeads: isPositiveNumber(raw.attnHeads) ? raw.attnHeads : (raw.kvHeads as number),
    kvHeads: raw.kvHeads as number,
    headDim: raw.headDim as number,
    maxContext: raw.maxContext as number,
    sourceUrl: '',
  };
  return { ...defaults, ...(raw as unknown as ModelSpec) };
}

function decodeCustomGpu(encoded: string): GpuSpec | null {
  const raw = decodeBase64UrlJson(encoded);
  if (!isRecord(raw)) return null;
  const valid =
    typeof raw.id === 'string' &&
    raw.id.length > 0 &&
    typeof raw.label === 'string' &&
    isPositiveNumber(raw.memoryGB) &&
    isPositiveNumber(raw.bandwidthGBs) &&
    isPositiveNumber(raw.bf16Tflops);
  if (!valid) return null;
  const defaults: GpuSpec = {
    id: raw.id as string,
    label: raw.label as string,
    vendor: 'NVIDIA',
    memoryGB: raw.memoryGB as number,
    bandwidthGBs: raw.bandwidthGBs as number,
    bf16Tflops: raw.bf16Tflops as number,
    supportsFp8: true,
    nvlink: false,
    interconnectGBs: 0,
    maxPerNode: 8,
  };
  return { ...defaults, ...(raw as unknown as GpuSpec) };
}

function upsertById<T extends { id: string }>(list: T[], item: T): T[] {
  const map = new Map<string, T>();
  for (const entry of list) {
    map.set(entry.id, entry);
  }
  map.set(item.id, item);
  return [...map.values()];
}

export function buildShareUrl(state: ShareableAppState, baseHref?: string): string {
  const url = new URL(
    baseHref ?? (typeof window !== 'undefined' ? window.location.href : 'http://localhost/'),
  );
  url.search = '';
  const params = new URLSearchParams();
  const defaults = createDefaultShareableState();

  if (state.tab !== defaults.tab) {
    params.set('tab', state.tab);
  }

  const setNumber = (key: string, value: number, defaultValue: number): void => {
    if (value !== defaultValue) {
      params.set(key, String(value));
    }
  };
  const setBool = (key: string, value: boolean, defaultValue: boolean): void => {
    if (value !== defaultValue) {
      params.set(key, value ? '1' : '0');
    }
  };

  if (state.hw.model.id !== defaults.hw.model.id) {
    params.set('m', state.hw.model.id);
  }
  if (isCustomModel(state.hw.model)) {
    params.set('cm', encodeBase64UrlJson(state.hw.model));
  }
  if (state.hw.gpu.id !== defaults.hw.gpu.id) {
    params.set('g', state.hw.gpu.id);
  }
  if (isCustomGpu(state.hw.gpu)) {
    params.set('cg', encodeBase64UrlJson(state.hw.gpu));
  }

  if (state.hw.quant.id !== defaults.hw.quant.id) {
    params.set('q', state.hw.quant.id);
  }
  setNumber('kv', state.hw.kvBytes, defaults.hw.kvBytes);
  setNumber('mu', state.hw.gpuMemoryUtilization, defaults.hw.gpuMemoryUtilization);
  setNumber('act', state.hw.activationOverheadGiB, defaults.hw.activationOverheadGiB);
  setNumber('ml', state.hw.maxModelLen, defaults.hw.maxModelLen);
  setNumber('bw', state.hw.bwEfficiency, defaults.hw.bwEfficiency);
  setNumber('mfu', state.hw.mfu, defaults.hw.mfu);

  setNumber('gc', state.plannerOptions.gpuCount, defaults.plannerOptions.gpuCount);
  setBool('pc', state.plannerOptions.enablePrefixCaching, defaults.plannerOptions.enablePrefixCaching);
  setBool(
    'pcp',
    state.plannerOptions.enableChunkedPrefill,
    defaults.plannerOptions.enableChunkedPrefill,
  );

  setNumber('in', state.workload.avgInputTokens, defaults.workload.avgInputTokens);
  setNumber('out', state.workload.avgOutputTokens, defaults.workload.avgOutputTokens);
  setNumber('pre', state.workload.sharedPrefixTokens, defaults.workload.sharedPrefixTokens);
  setNumber('qps', state.workload.targetQps, defaults.workload.targetQps);
  setNumber('sttft', state.workload.sloTtftMs, defaults.workload.sloTtftMs);
  setNumber('stpot', state.workload.sloTpotMs, defaults.workload.sloTpotMs);
  setNumber('mns', state.workload.maxNumSeqs, defaults.workload.maxNumSeqs);

  setNumber('tp', state.simOptions.tp, defaults.simOptions.tp);
  setNumber('ar', state.simOptions.arrivalRate, defaults.simOptions.arrivalRate);
  setNumber('si', state.simOptions.avgInputTokens, defaults.simOptions.avgInputTokens);
  setNumber('so', state.simOptions.avgOutputTokens, defaults.simOptions.avgOutputTokens);
  setNumber('sp', state.simOptions.sharedPrefixTokens, defaults.simOptions.sharedPrefixTokens);
  setNumber('tpl', state.simOptions.templates, defaults.simOptions.templates);
  setNumber('smns', state.simOptions.maxNumSeqs, defaults.simOptions.maxNumSeqs);
  setNumber('sbt', state.simOptions.maxNumBatchedTokens, defaults.simOptions.maxNumBatchedTokens);
  setBool(
    'sc',
    state.simOptions.enableChunkedPrefill,
    defaults.simOptions.enableChunkedPrefill,
  );
  setBool(
    'spc',
    state.simOptions.enablePrefixCaching,
    defaults.simOptions.enablePrefixCaching,
  );
  setBool('spr', state.simOptions.enablePreemption, defaults.simOptions.enablePreemption);
  if (state.simOptions.trafficPattern !== defaults.simOptions.trafficPattern) {
    params.set('pat', state.simOptions.trafficPattern);
  }

  url.search = params.toString();
  return url.toString();
}

function parseNumber(
  params: URLSearchParams,
  key: string,
  min: number,
  max: number,
  fallbackValue: number,
  integer = false,
): number {
  const raw = params.get(key);
  if (raw === null || raw.trim() === '') return fallbackValue;
  const value = Number(raw);
  if (!Number.isFinite(value)) return fallbackValue;
  const clamped = Math.min(max, Math.max(min, value));
  return integer ? Math.round(clamped) : clamped;
}

function parseBool(
  params: URLSearchParams,
  key: string,
  fallbackValue: boolean,
): boolean {
  const raw = params.get(key);
  if (raw === '1') return true;
  if (raw === '0') return false;
  return fallbackValue;
}

export function parseShareableState(
  search: string,
  fallback: ShareableAppState,
): ShareableAppState {
  const params = new URLSearchParams(search);
  const next = structuredClone(fallback);

  const tabParam = params.get('tab');
  if (tabParam === 'simulator' || tabParam === 'planner' || tabParam === 'benchmark') {
    next.tab = tabParam;
  }

  const cmRaw = params.get('cm');
  const decodedModel = cmRaw !== null ? decodeCustomModel(cmRaw) : null;
  if (decodedModel) {
    next.customModels = upsertById(next.customModels, decodedModel);
  }

  const cgRaw = params.get('cg');
  const decodedGpu = cgRaw !== null ? decodeCustomGpu(cgRaw) : null;
  if (decodedGpu) {
    next.customGpus = upsertById(next.customGpus, decodedGpu);
  }

  const mParam = params.get('m');
  if (decodedModel && (mParam === null || mParam === decodedModel.id)) {
    next.hw.model = decodedModel;
  } else if (mParam !== null && mParam !== '') {
    next.hw.model = findModel(mParam, next.customModels);
  }

  const gParam = params.get('g');
  if (decodedGpu && (gParam === null || gParam === decodedGpu.id)) {
    next.hw.gpu = decodedGpu;
  } else if (gParam !== null && gParam !== '') {
    next.hw.gpu = findGpu(gParam, next.customGpus);
  }

  const qParam = params.get('q');
  if (qParam !== null && WEIGHT_QUANTS.some((q) => q.id === qParam)) {
    next.hw.quant = findQuant(qParam);
  }

  const kvRaw = params.get('kv');
  if (kvRaw !== null && kvRaw.trim() !== '') {
    const kv = Number(kvRaw);
    if (kv === 1 || kv === 2) {
      next.hw.kvBytes = kv;
    }
  }
  next.hw.gpuMemoryUtilization = parseNumber(
    params,
    'mu',
    0.5,
    0.99,
    next.hw.gpuMemoryUtilization,
  );
  next.hw.activationOverheadGiB = parseNumber(
    params,
    'act',
    0,
    32,
    next.hw.activationOverheadGiB,
  );
  next.hw.maxModelLen = parseNumber(
    params,
    'ml',
    256,
    1048576,
    next.hw.maxModelLen,
    true,
  );
  next.hw.bwEfficiency = parseNumber(params, 'bw', 0.2, 0.98, next.hw.bwEfficiency);
  next.hw.mfu = parseNumber(params, 'mfu', 0.05, 0.95, next.hw.mfu);

  next.plannerOptions.gpuCount = parseNumber(
    params,
    'gc',
    1,
    128,
    next.plannerOptions.gpuCount,
    true,
  );
  next.plannerOptions.enablePrefixCaching = parseBool(
    params,
    'pc',
    next.plannerOptions.enablePrefixCaching,
  );
  next.plannerOptions.enableChunkedPrefill = parseBool(
    params,
    'pcp',
    next.plannerOptions.enableChunkedPrefill,
  );

  next.workload.avgInputTokens = parseNumber(
    params,
    'in',
    16,
    131072,
    next.workload.avgInputTokens,
    true,
  );
  next.workload.avgOutputTokens = parseNumber(
    params,
    'out',
    1,
    32768,
    next.workload.avgOutputTokens,
    true,
  );
  next.workload.sharedPrefixTokens = parseNumber(
    params,
    'pre',
    0,
    131072,
    next.workload.sharedPrefixTokens,
    true,
  );
  next.workload.targetQps = parseNumber(
    params,
    'qps',
    0.1,
    1000,
    next.workload.targetQps,
  );
  next.workload.sloTtftMs = parseNumber(
    params,
    'sttft',
    10,
    60000,
    next.workload.sloTtftMs,
  );
  next.workload.sloTpotMs = parseNumber(
    params,
    'stpot',
    1,
    5000,
    next.workload.sloTpotMs,
  );
  next.workload.maxNumSeqs = parseNumber(
    params,
    'mns',
    1,
    4096,
    next.workload.maxNumSeqs,
    true,
  );

  next.simOptions.tp = parseNumber(params, 'tp', 1, 64, next.simOptions.tp, true);
  next.simOptions.arrivalRate = parseNumber(
    params,
    'ar',
    0.05,
    200,
    next.simOptions.arrivalRate,
  );
  next.simOptions.avgInputTokens = parseNumber(
    params,
    'si',
    1,
    131072,
    next.simOptions.avgInputTokens,
    true,
  );
  next.simOptions.avgOutputTokens = parseNumber(
    params,
    'so',
    1,
    131072,
    next.simOptions.avgOutputTokens,
    true,
  );
  next.simOptions.sharedPrefixTokens = parseNumber(
    params,
    'sp',
    0,
    131072,
    next.simOptions.sharedPrefixTokens,
    true,
  );
  next.simOptions.templates = parseNumber(
    params,
    'tpl',
    1,
    32,
    next.simOptions.templates,
    true,
  );
  next.simOptions.maxNumSeqs = parseNumber(
    params,
    'smns',
    1,
    4096,
    next.simOptions.maxNumSeqs,
    true,
  );
  next.simOptions.maxNumBatchedTokens = parseNumber(
    params,
    'sbt',
    16,
    131072,
    next.simOptions.maxNumBatchedTokens,
    true,
  );
  next.simOptions.enableChunkedPrefill = parseBool(
    params,
    'sc',
    next.simOptions.enableChunkedPrefill,
  );
  next.simOptions.enablePrefixCaching = parseBool(
    params,
    'spc',
    next.simOptions.enablePrefixCaching,
  );
  next.simOptions.enablePreemption = parseBool(
    params,
    'spr',
    next.simOptions.enablePreemption,
  );
  const pat = params.get('pat');
  if (pat === 'poisson' || pat === 'burst') {
    next.simOptions.trafficPattern = pat;
  }

  return next;
}
