import { describe, expect, it } from 'vitest';
import { buildCustomGpu, parseModelConfigJson } from '../data/customSpec';
import { findGpu, findModel, findQuant } from '../data/hardware';
import {
  buildShareUrl,
  createDefaultShareableState,
  parseShareableState,
  type ShareableAppState,
} from './urlState';

function buildCustomFixtures() {
  const customModel = {
    ...parseModelConfigJson(
      {
        model_type: 'qwen3',
        hidden_size: 4096,
        intermediate_size: 12288,
        num_hidden_layers: 40,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 151936,
        max_position_embeddings: 32768,
      },
      { label: '自定义 模型 🚀' },
    ),
    id: 'custom-m-test123',
    label: '自定义 模型 🚀',
  };

  const customGpu = {
    ...buildCustomGpu({
      label: '自研加速卡 X1',
      memoryGB: 128,
      bandwidthGBs: 3200,
      bf16Tflops: 780,
      supportsFp8: true,
      nvlink: false,
      interconnectGBs: 64,
      maxPerNode: 8,
    }),
    id: 'custom-g-abc',
    label: '自研加速卡 X1',
  };

  return { customModel, customGpu };
}

describe('urlState defaults and tabs', () => {
  it('createDefaultShareableState resolves canonical entries and fresh copies', () => {
    const a = createDefaultShareableState();
    const b = createDefaultShareableState();
    expect(a.tab).toBe('simulator');
    expect(a.customModels).toEqual([]);
    expect(a.customGpus).toEqual([]);
    expect(a.hw.model).toBe(findModel(a.hw.model.id));
    expect(a.hw.gpu).toBe(findGpu(a.hw.gpu.id));
    expect(a.hw.model).toBe(b.hw.model);
    expect(a.hw).not.toBe(b.hw);
    expect(a.workload).not.toBe(b.workload);
    a.workload.targetQps = 999;
    expect(b.workload.targetQps).not.toBe(999);
  });

  it('produces an empty search for default state and round-trips identically', () => {
    const defaults = createDefaultShareableState();
    const url = new URL(buildShareUrl(defaults, 'https://klavier-onn.github.io/kvlens/?foo=bar'));
    expect(url.search).toBe('');
    expect(url.pathname).toBe('/kvlens/');
    expect(url.href).toBe('https://klavier-onn.github.io/kvlens/');

    const parsed = parseShareableState(url.search, defaults);
    expect(parsed).toEqual(defaults);
    expect(parsed.hw.model).toEqual(findModel(defaults.hw.model.id));
    expect(parsed.hw.gpu).toEqual(findGpu(defaults.hw.gpu.id));
  });

  it('parses standalone tab params and handles invalid or missing tab safely', () => {
    const defaults = createDefaultShareableState();
    for (const tab of ['planner', 'benchmark'] as const) {
      const url = new URL(buildShareUrl({ ...defaults, tab }, 'https://example.com/kvlens/'));
      expect(url.search).toBe(`?tab=${tab}`);
      const parsed = parseShareableState(url.search, defaults);
      expect(parsed).toEqual({ ...defaults, tab });
    }

    expect(parseShareableState('?tab=planner', defaults).tab).toBe('planner');
    expect(parseShareableState('?tab=benchmark', defaults).tab).toBe('benchmark');
    expect(parseShareableState('?tab=invalid', defaults).tab).toBe('simulator');

    const plannerFallback: ShareableAppState = { ...defaults, tab: 'planner' };
    expect(parseShareableState('', plannerFallback).tab).toBe('planner');
    expect(parseShareableState('?tab=invalid', plannerFallback).tab).toBe('planner');
  });
});

describe('urlState customized state round-trip', () => {
  it('round-trips non-default hardware, workload, planner, and simulator options exactly', () => {
    const state = createDefaultShareableState();
    state.tab = 'benchmark';
    state.hw = {
      ...state.hw,
      model: findModel('deepseek-r1'),
      gpu: findGpu('h100-sxm'),
      quant: findQuant('int4'),
      kvBytes: 1,
      gpuMemoryUtilization: 0.873,
      activationOverheadGiB: 3.75,
      maxModelLen: 32768,
      bwEfficiency: 0.6371,
      mfu: 0.4823,
    };
    state.plannerOptions = {
      gpuCount: 8,
      enablePrefixCaching: false,
      enableChunkedPrefill: false,
    };
    state.workload = {
      avgInputTokens: 2048,
      avgOutputTokens: 512,
      sharedPrefixTokens: 256,
      targetQps: 12.5,
      sloTtftMs: 1200,
      sloTpotMs: 40,
      maxNumSeqs: 256,
    };
    state.simOptions = {
      ...state.simOptions,
      tp: 4,
      arrivalRate: 7.25,
      avgInputTokens: 512,
      avgOutputTokens: 128,
      sharedPrefixTokens: 64,
      templates: 5,
      maxNumSeqs: 96,
      maxNumBatchedTokens: 4096,
      enableChunkedPrefill: false,
      enablePrefixCaching: false,
      enablePreemption: false,
      trafficPattern: 'burst',
    };

    const href = buildShareUrl(state, 'https://klavier-onn.github.io/kvlens/');
    const url = new URL(href);
    expect(url.searchParams.get('tab')).toBe('benchmark');
    const parsed = parseShareableState(url.search, createDefaultShareableState());
    expect(parsed).toEqual(state);

    // Also round-trip starting from a non-default fallback (params override all fields).
    const otherFallback = createDefaultShareableState();
    otherFallback.hw.bwEfficiency = 0.33;
    otherFallback.workload.targetQps = 1;
    expect(parseShareableState(url.search, otherFallback)).toEqual(state);
  });

  it('omits default values so small changes yield compact URLs', () => {
    const state = createDefaultShareableState();
    state.workload.targetQps = 9;
    const url = new URL(buildShareUrl(state, 'https://example.com/kvlens/?old=1#keep'));
    expect(url.search).toBe('?qps=9');
    expect(url.pathname).toBe('/kvlens/');
    expect(url.hash).toBe('#keep');
    expect([...url.searchParams.keys()]).toEqual(['qps']);
  });
});

describe('urlState custom model and GPU sharing', () => {
  it('round-trips Unicode custom specs, embeds them in lookup arrays, and supports later id changes', () => {
    const { customModel, customGpu } = buildCustomFixtures();
    const state = createDefaultShareableState();
    state.hw.model = customModel;
    state.hw.gpu = customGpu;
    state.customModels = [customModel];
    state.customGpus = [customGpu];

    const search = new URL(buildShareUrl(state, 'https://example.com/kvlens/')).search;
    const rawParams = new URLSearchParams(search);
    expect(rawParams.get('m')).toBe(customModel.id);
    expect(rawParams.get('g')).toBe(customGpu.id);
    expect(rawParams.get('cm')).toMatch(/^[A-Za-z0-9_-]+$/);
    expect(rawParams.get('cg')).toMatch(/^[A-Za-z0-9_-]+$/);

    // Recipient browser with empty localStorage / empty custom lists.
    const freshDefaults = createDefaultShareableState();
    const parsed = parseShareableState(search, freshDefaults);
    expect(parsed.hw.model).toEqual(customModel);
    expect(parsed.hw.gpu).toEqual(customGpu);
    expect(parsed.customModels).toHaveLength(1);
    expect(parsed.customModels[0]).toEqual(customModel);
    expect(parsed.customGpus).toHaveLength(1);
    expect(parsed.customGpus[0]).toEqual(customGpu);

    // Changing m / g on top of the shared search resolves built-in models/GPUs properly.
    const changedParams = new URLSearchParams(search);
    changedParams.set('m', 'qwen3-8b');
    changedParams.set('g', 'h100-sxm');
    const changed = parseShareableState(changedParams.toString(), freshDefaults);
    expect(changed.hw.model).toEqual(findModel('qwen3-8b'));
    expect(changed.hw.gpu).toEqual(findGpu('h100-sxm'));
    expect(changed.customModels).toContainEqual(customModel);
    expect(changed.customGpus).toContainEqual(customGpu);

    // Later param changes can switch back by id using customModels/customGpus for lookup,
    // even when cm/cg are absent from the subsequent URL.
    const backParams = new URLSearchParams(changedParams);
    backParams.delete('cm');
    backParams.delete('cg');
    backParams.set('m', customModel.id);
    backParams.set('g', customGpu.id);
    const backToCustom = parseShareableState(backParams.toString(), {
      ...freshDefaults,
      customModels: changed.customModels,
      customGpus: changed.customGpus,
    });
    expect(backToCustom.hw.model).toEqual(customModel);
    expect(backToCustom.hw.gpu).toEqual(customGpu);

    // Also resolves custom ids from fallback's customModels / customGpus.
    const fromFallbackOnly = parseShareableState(
      `m=${customModel.id}&g=${customGpu.id}`,
      { ...freshDefaults, customModels: [customModel], customGpus: [customGpu] },
    );
    expect(fromFallbackOnly.hw.model).toEqual(customModel);
    expect(fromFallbackOnly.hw.gpu).toEqual(customGpu);
  });

  it('deduplicates custom specs by id when cm/cg overlap with fallback lists', () => {
    const { customModel, customGpu } = buildCustomFixtures();
    const state = createDefaultShareableState();
    state.hw.model = customModel;
    state.hw.gpu = customGpu;

    const search = new URL(buildShareUrl(state, 'https://example.com/')).search;
    const staleModel = { ...customModel, label: 'Old label' };
    const staleGpu = { ...customGpu, label: 'Old GPU label' };
    const fallback: ShareableAppState = {
      ...createDefaultShareableState(),
      customModels: [staleModel, customModel],
      customGpus: [staleGpu],
    };
    const parsed = parseShareableState(search, fallback);
    expect(parsed.customModels).toHaveLength(1);
    expect(parsed.customModels[0].label).toBe(customModel.label);
    expect(parsed.customGpus).toHaveLength(1);
    expect(parsed.customGpus[0].label).toBe(customGpu.label);
  });

  it('restores custom model from cm even when m param is omitted', () => {
    const { customModel } = buildCustomFixtures();
    const state = createDefaultShareableState();
    state.hw.model = customModel;
    const params = new URLSearchParams(new URL(buildShareUrl(state, 'https://example.com/')).search);
    params.delete('m');
    const parsed = parseShareableState(params.toString(), createDefaultShareableState());
    expect(parsed.hw.model).toEqual(customModel);
  });
});

describe('urlState corrupt or hostile input handling', () => {
  it('never throws on corrupt cm/cg or garbage numeric values and falls back safely', () => {
    const defaults = createDefaultShareableState();
    const customFallback: ShareableAppState = {
      ...defaults,
      hw: {
        ...defaults.hw,
        model: findModel('qwen3-32b'),
        gpu: findGpu('mi300x'),
        quant: findQuant('bf16'),
      },
    };

    const toB64Url = (text: string): string => {
      const bytes = new TextEncoder().encode(text);
      let binary = '';
      for (const byte of bytes) binary += String.fromCharCode(byte);
      return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
    };

    const badModelJson = toB64Url(JSON.stringify({ id: 'x', architecture: 'bogus' }));
    const badGpuJson = toB64Url(JSON.stringify({ id: 'g', label: 'g', memoryGB: -10 }));
    const nonObjectJson = toB64Url('[1,2,3]');

    const search =
      '?cm=%%%bad&cg=not*base64!&bw=abc&tp=-5&kv=3&mu=99&q=not-a-quant&pc=maybe&pat=chaotic' +
      `&m=custom-unknown-missing`;
    expect(() => parseShareableState(search, customFallback)).not.toThrow();

    const parsed = parseShareableState(search, customFallback);
    expect(parsed.hw.bwEfficiency).toBe(customFallback.hw.bwEfficiency);
    expect(parsed.simOptions.tp).toBeGreaterThanOrEqual(1);
    expect(parsed.simOptions.tp).toBeLessThanOrEqual(64);
    expect(parsed.hw.kvBytes).toBe(customFallback.hw.kvBytes);
    expect(parsed.hw.gpuMemoryUtilization).toBeLessThanOrEqual(0.99);
    expect(parsed.hw.quant.id).toBe(customFallback.hw.quant.id);
    expect(parsed.plannerOptions.enablePrefixCaching).toBe(
      customFallback.plannerOptions.enablePrefixCaching,
    );
    expect(parsed.simOptions.trafficPattern).toBe('poisson');

    // Invalid cm/cg payloads are ignored without touching model/GPU when m/g are absent.
    const onlyBadCm = parseShareableState(
      `cm=${encodeURIComponent('%%%bad')}&cg=${badGpuJson}`,
      customFallback,
    );
    expect(onlyBadCm.hw.model).toEqual(customFallback.hw.model);
    expect(onlyBadCm.hw.gpu).toEqual(customFallback.hw.gpu);
    expect(onlyBadCm.customModels).toEqual([]);
    expect(onlyBadCm.customGpus).toEqual([]);

    const schemaBad = parseShareableState(
      `cm=${badModelJson}&cg=${nonObjectJson}`,
      customFallback,
    );
    expect(schemaBad.hw.model).toEqual(customFallback.hw.model);
    expect(schemaBad.hw.gpu).toEqual(customFallback.hw.gpu);

    // Numeric bounds are clamped to sane ranges.
    const clamped = parseShareableState(
      '?bw=5&mfu=0.001&ml=10&gc=999&in=-3&sttft=1',
      customFallback,
    );
    expect(clamped.hw.bwEfficiency).toBe(0.98);
    expect(clamped.hw.mfu).toBe(0.05);
    expect(clamped.hw.maxModelLen).toBe(256);
    expect(clamped.plannerOptions.gpuCount).toBe(128);
    expect(clamped.workload.avgInputTokens).toBe(16);
    expect(clamped.workload.sloTtftMs).toBe(10);
  });
});

describe('urlState base URL handling', () => {
  it('preserves GitHub Pages subpath pathname and drops stale query params', () => {
    const state = createDefaultShareableState();
    state.tab = 'planner';
    const url = new URL(buildShareUrl(state, 'https://klavier-onn.github.io/kvlens/?foo=bar'));
    expect(url.origin).toBe('https://klavier-onn.github.io');
    expect(url.pathname).toBe('/kvlens/');
    expect(url.search).toBe('?tab=planner');
    expect(url.searchParams.has('foo')).toBe(false);
  });

  it('uses localhost fallback when baseHref is omitted outside a browser window', () => {
    const url = new URL(buildShareUrl(createDefaultShareableState()));
    expect(url.pathname).toBe('/');
    expect(url.search).toBe('');
  });
});
