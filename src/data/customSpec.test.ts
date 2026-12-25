import { describe, expect, it } from 'vitest';
import {
  buildCustomGpu,
  fetchModelFromHuggingFace,
  normalizeHfRepoInput,
  parseModelConfigJson,
} from './customSpec';

const QWEN3_8B_CONFIG = {
  architectures: ['Qwen3ForCausalLM'],
  attention_bias: false,
  attention_dropout: 0.0,
  bos_token_id: 151643,
  eos_token_id: 151645,
  head_dim: 128,
  hidden_act: 'silu',
  hidden_size: 4096,
  initializer_range: 0.02,
  intermediate_size: 12288,
  max_position_embeddings: 40960,
  max_window_layers: 36,
  model_type: 'qwen3',
  num_attention_heads: 32,
  num_hidden_layers: 36,
  num_key_value_heads: 8,
  rms_norm_eps: 1e-6,
  rope_theta: 1000000,
  tie_word_embeddings: false,
  torch_dtype: 'bfloat16',
  use_cache: true,
  vocab_size: 151936,
};

const DEEPSEEK_MLA_MOE_CONFIG = {
  architectures: ['DeepseekV3ForCausalLM'],
  model_type: 'deepseek_v3',
  kv_lora_rank: 512,
  q_lora_rank: 1536,
  qk_rope_head_dim: 64,
  qk_nope_head_dim: 128,
  v_head_dim: 128,
  n_routed_experts: 256,
  n_shared_experts: 1,
  num_experts_per_tok: 8,
  moe_intermediate_size: 2048,
  intermediate_size: 18432,
  first_k_dense_replace: 3,
  num_hidden_layers: 61,
  hidden_size: 7168,
  num_attention_heads: 128,
  num_key_value_heads: 128,
  vocab_size: 129280,
  max_position_embeddings: 163840,
  tie_word_embeddings: false,
  quantization_config: { quant_method: 'fp8', fmt: 'e4m3' },
};

type MockReply = { ok: boolean; status?: number; body?: unknown };

function createMockFetch(handler: (url: string) => MockReply | Promise<MockReply> | never) {
  const urls: string[] = [];
  const fn = (async (input: string | URL | Request) => {
    const url =
      typeof input === 'string' ? input : input instanceof URL ? input.href : input.url;
    urls.push(url);
    const reply = await handler(url);
    return {
      ok: reply.ok,
      status: reply.status ?? (reply.ok ? 200 : 500),
      json: async () => reply.body,
    } as Response;
  }) as unknown as typeof fetch;
  return { fn, urls };
}

describe('parseModelConfigJson', () => {
  it('parses Qwen3-8B config into GQA with accurate parameter estimate and deterministic id', () => {
    const spec = parseModelConfigJson(QWEN3_8B_CONFIG);
    expect(spec.architecture).toBe('gqa');
    expect(spec.layers).toBe(36);
    expect(spec.hiddenSize).toBe(4096);
    expect(spec.attnHeads).toBe(32);
    expect(spec.kvHeads).toBe(8);
    expect(spec.headDim).toBe(128);
    expect(spec.maxContext).toBe(40960);
    expect(spec.isMoe).toBe(false);
    expect(spec.nativeFp8).toBe(false);
    expect(spec.activeParamsB).toBe(spec.paramsB);
    expect(spec.paramsB).toBeGreaterThanOrEqual(8.19 * 0.95);
    expect(spec.paramsB).toBeLessThanOrEqual(8.19 * 1.05);
    expect(spec.paramsB).toBeCloseTo(8.19, 2);
    expect(spec.id.startsWith('custom-m-')).toBe(true);

    // JSON string input produces the exact same spec and ID.
    const fromString = parseModelConfigJson(JSON.stringify(QWEN3_8B_CONFIG));
    expect(fromString).toEqual(spec);

    // Deterministic ID: identical topology -> identical ID, label does not affect ID.
    expect(parseModelConfigJson(QWEN3_8B_CONFIG).id).toBe(
      parseModelConfigJson(QWEN3_8B_CONFIG, { label: 'My Alias' }).id,
    );

    // Structural edit changes ID.
    const edited = parseModelConfigJson({ ...QWEN3_8B_CONFIG, num_hidden_layers: 40 });
    expect(edited.id).not.toBe(spec.id);
  });

  it('parses DeepSeek-style MLA MoE config with FP8 and active parameter estimate', () => {
    const spec = parseModelConfigJson(DEEPSEEK_MLA_MOE_CONFIG);
    expect(spec.architecture).toBe('mla');
    expect(spec.isMoe).toBe(true);
    expect(spec.nativeFp8).toBe(true);
    expect(spec.kvLoraRank).toBe(512);
    expect(spec.qkRopeHeadDim).toBe(64);
    expect(spec.kvHeads).toBe(128);
    expect(spec.headDim).toBe(128);
    expect(spec.maxContext).toBe(163840);
    expect(spec.activeParamsB).toBeGreaterThan(25);
    expect(spec.activeParamsB).toBeLessThan(50);
    expect(spec.activeParamsB).toBeCloseTo(37, 0);
    expect(spec.paramsB).toBeGreaterThan(600);
    expect(spec.activeParamsB).toBeLessThan(spec.paramsB);
  });

  it('parses DeepSeek MLA MoE config even without optional q_lora_rank', () => {
    const rest: Record<string, unknown> = { ...DEEPSEEK_MLA_MOE_CONFIG };
    delete rest.q_lora_rank;
    const spec = parseModelConfigJson(rest);
    expect(spec.architecture).toBe('mla');
    expect(spec.isMoe).toBe(true);
    expect(spec.activeParamsB).toBeGreaterThan(25);
    expect(spec.activeParamsB).toBeLessThan(50);
  });

  it('uses exactParamsB for total and scales activeParamsB proportionally for MoE', () => {
    const spec = parseModelConfigJson(DEEPSEEK_MLA_MOE_CONFIG, { exactParamsB: 685.4 });
    expect(spec.paramsB).toBe(685.4);
    expect(spec.activeParamsB).toBeGreaterThan(25);
    expect(spec.activeParamsB).toBeLessThan(spec.paramsB);

    const ratio = spec.activeParamsB / spec.paramsB;
    expect(ratio).toBeGreaterThan(0.04);
    expect(ratio).toBeLessThan(0.1);
  });

  it('estimates Qwen3-30B-A3B MoE using num_experts and GQA topology', () => {
    const spec = parseModelConfigJson({
      model_type: 'qwen3_moe',
      hidden_size: 2048,
      intermediate_size: 6144,
      moe_intermediate_size: 768,
      num_hidden_layers: 48,
      num_attention_heads: 32,
      num_key_value_heads: 4,
      head_dim: 128,
      vocab_size: 151936,
      tie_word_embeddings: false,
      num_experts: 128,
      num_experts_per_tok: 8,
      decoder_sparse_step: 1,
      mlp_only_layers: [],
      max_position_embeddings: 40960,
    });
    expect(spec.architecture).toBe('gqa');
    expect(spec.isMoe).toBe(true);
    expect(spec.paramsB).toBeGreaterThan(30.53 * 0.95);
    expect(spec.paramsB).toBeLessThan(30.53 * 1.05);
    expect(spec.activeParamsB).toBeGreaterThan(2.5);
    expect(spec.activeParamsB).toBeLessThan(4);
  });

  it('respects mlp_only_layers and first_k_dense_replace when computing active MoE params', () => {
    const base = {
      hidden_size: 1024,
      intermediate_size: 4096,
      moe_intermediate_size: 512,
      num_hidden_layers: 12,
      num_attention_heads: 16,
      num_key_value_heads: 4,
      vocab_size: 32000,
      num_experts: 16,
      num_experts_per_tok: 2,
    };
    const allMoe = parseModelConfigJson(base);
    const partiallyDense = parseModelConfigJson({
      ...base,
      first_k_dense_replace: 2,
      mlp_only_layers: [2, 3],
    });
    expect(partiallyDense.paramsB).toBeLessThan(allMoe.paramsB);
    expect(partiallyDense.activeParamsB).toBeGreaterThan(allMoe.activeParamsB);

    // decoder_sparse_step = 2 makes odd 1-indexed layers MoE and even ones dense.
    const sparse = parseModelConfigJson({ ...base, decoder_sparse_step: 2 });
    expect(sparse.paramsB).toBeLessThan(allMoe.paramsB);
    expect(sparse.activeParamsB).toBeGreaterThan(allMoe.activeParamsB);
  });

  it('unwraps nested text_config for multimodal models like Mistral3 with top-level fallbacks', () => {
    const spec = parseModelConfigJson({
      architectures: ['Mistral3ForConditionalGeneration'],
      model_type: 'mistral3',
      max_position_embeddings: 131072,
      quantization_config: { quant_method: 'fp8' },
      vision_config: { hidden_size: 4096, num_hidden_layers: 24, num_attention_heads: 16 },
      text_config: {
        model_type: 'mistral',
        hidden_size: 5120,
        head_dim: 128,
        intermediate_size: 32768,
        num_attention_heads: 32,
        num_hidden_layers: 40,
        num_key_value_heads: 8,
        vocab_size: 131072,
        tie_word_embeddings: false,
      },
    });
    expect(spec.layers).toBe(40);
    expect(spec.hiddenSize).toBe(5120);
    expect(spec.attnHeads).toBe(32);
    expect(spec.kvHeads).toBe(8);
    expect(spec.headDim).toBe(128);
    expect(spec.architecture).toBe('gqa');
    expect(spec.maxContext).toBe(131072);
    expect(spec.nativeFp8).toBe(true);
    // Vision tower layers (24) must not be used.
    expect(spec.layers).not.toBe(24);
  });

  it('detects MHA when num_key_value_heads is omitted or equal to num_attention_heads', () => {
    const withoutKvHeads = { ...QWEN3_8B_CONFIG } as Record<string, unknown>;
    delete withoutKvHeads.num_key_value_heads;
    const mha1 = parseModelConfigJson(withoutKvHeads);
    expect(mha1.architecture).toBe('mha');
    expect(mha1.kvHeads).toBe(mha1.attnHeads);

    const equalKvHeads = parseModelConfigJson({
      ...QWEN3_8B_CONFIG,
      num_key_value_heads: 32,
    });
    expect(equalKvHeads.architecture).toBe('mha');
    expect(equalKvHeads.kvHeads).toBe(32);
  });

  it('derives headDim from hiddenSize / attnHeads when head_dim is absent and respects labels/hfRepo', () => {
    const cfg = { ...QWEN3_8B_CONFIG } as Record<string, unknown>;
    delete cfg.head_dim;
    const spec = parseModelConfigJson(cfg, { hfRepo: 'my-org/my-model' });
    expect(spec.headDim).toBe(128);
    expect(spec.label).toBe('my-model');
    expect(spec.hfRepo).toBe('my-org/my-model');
    expect(spec.sourceUrl).toBe('https://huggingface.co/my-org/my-model/blob/main/config.json');

    const customLabel = parseModelConfigJson(cfg, { label: '  My Custom 8B  ', hfRepo: '' });
    expect(customLabel.label).toBe('My Custom 8B');
    expect(customLabel.hfRepo).toBe('');
    expect(customLabel.sourceUrl).toBe('');

    const fallbackLabel = parseModelConfigJson(cfg);
    expect(fallbackLabel.label).toContain('36L');
    expect(fallbackLabel.label).toContain('8.2B');
  });

  it('throws clear errors for malformed JSON and non-object roots', () => {
    expect(() => parseModelConfigJson('{"num_hidden_layers": 36,')).toThrow(/^Invalid JSON:/);
    expect(() => parseModelConfigJson('[1, 2, 3]')).toThrow(/JSON object/);
    expect(() => parseModelConfigJson('null')).toThrow(/JSON object/);
    expect(() =>
      parseModelConfigJson(null as unknown as Record<string, unknown>),
    ).toThrow(/JSON object/);
  });

  it('throws descriptive errors naming missing or invalid required fields', () => {
    const missingLayers = { ...QWEN3_8B_CONFIG } as Record<string, unknown>;
    delete missingLayers.num_hidden_layers;
    expect(() => parseModelConfigJson(missingLayers)).toThrow(/num_hidden_layers/);

    expect(() =>
      parseModelConfigJson({ ...QWEN3_8B_CONFIG, num_attention_heads: 0 }),
    ).toThrow(/num_attention_heads/);
    expect(() =>
      parseModelConfigJson({ ...QWEN3_8B_CONFIG, hidden_size: -4096 }),
    ).toThrow(/hidden_size/);
    expect(() =>
      parseModelConfigJson({ ...QWEN3_8B_CONFIG, num_hidden_layers: 1.5 }),
    ).toThrow(/num_hidden_layers/);
    expect(() =>
      parseModelConfigJson({ ...QWEN3_8B_CONFIG, num_key_value_heads: 0 }),
    ).toThrow(/num_key_value_heads/);
  });

  it('throws when num_attention_heads is not divisible by num_key_value_heads', () => {
    expect(() =>
      parseModelConfigJson({
        ...QWEN3_8B_CONFIG,
        num_attention_heads: 20,
        num_key_value_heads: 8,
      }),
    ).toThrow(/divisible/);
  });

  it('rejects hybrid linear-attention configs including nested text_config', () => {
    expect(() =>
      parseModelConfigJson({
        ...QWEN3_8B_CONFIG,
        full_attention_interval: 4,
        linear_num_key_heads: 16,
      }),
    ).toThrow(/Hybrid linear\/full attention configs are not supported/);

    expect(() =>
      parseModelConfigJson({
        model_type: 'qwen3_5',
        text_config: {
          ...QWEN3_8B_CONFIG,
          linear_num_key_heads: 16,
        },
      }),
    ).toThrow(/Hybrid linear\/full attention configs are not supported/);

    expect(() =>
      parseModelConfigJson({
        ...QWEN3_8B_CONFIG,
        linear_key_head_dim: 128,
      }),
    ).toThrow(/Hybrid linear\/full attention configs are not supported/);
  });
});

describe('normalizeHfRepoInput', () => {
  it('accepts repo IDs, full URLs, and URLs with subpaths or whitespace', () => {
    expect(normalizeHfRepoInput('Qwen/Qwen3-8B')).toBe('Qwen/Qwen3-8B');
    expect(normalizeHfRepoInput('  Qwen/Qwen3-8B/  ')).toBe('Qwen/Qwen3-8B');
    expect(normalizeHfRepoInput('https://huggingface.co/Qwen/Qwen3-8B')).toBe('Qwen/Qwen3-8B');
    expect(normalizeHfRepoInput('https://huggingface.co/Qwen/Qwen3-8B/tree/main')).toBe(
      'Qwen/Qwen3-8B',
    );
    expect(
      normalizeHfRepoInput('https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json'),
    ).toBe('Qwen/Qwen3-8B');
    expect(
      normalizeHfRepoInput('https://huggingface.co/Qwen/Qwen3-8B/resolve/main/config.json'),
    ).toBe('Qwen/Qwen3-8B');
    expect(
      normalizeHfRepoInput('https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json'),
    ).toBe('Qwen/Qwen3-8B');
    expect(normalizeHfRepoInput('HTTPS://WWW.HUGGINGFACE.CO/Qwen/Qwen3-8B/')).toBe(
      'Qwen/Qwen3-8B',
    );
  });

  it('rejects invalid repo strings', () => {
    for (const bad of ['justname', 'a/b/c', '', '   ', '../etc', 'a/../b', 'https://huggingface.co/Qwen']) {
      expect(() => normalizeHfRepoInput(bad)).toThrow(
        'Enter a Hugging Face repo ID like org/model-name or a huggingface.co/model URL',
      );
    }
  });
});

describe('fetchModelFromHuggingFace', () => {
  it('fetches config and safetensors metadata, applying exact params and repo labels', async () => {
    const { fn, urls } = createMockFetch((url) => {
      if (url === 'https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json') {
        return { ok: true, body: QWEN3_8B_CONFIG };
      }
      if (url === 'https://huggingface.co/api/models/Qwen/Qwen3-8B') {
        return {
          ok: true,
          body: { safetensors: { total: 8_500_000_000 }, tags: ['text-generation'] },
        };
      }
      return { ok: false, status: 404 };
    });

    const spec = await fetchModelFromHuggingFace(
      'https://huggingface.co/Qwen/Qwen3-8B/tree/main',
      fn,
    );
    expect(urls).toContain('https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json');
    expect(urls).toContain('https://huggingface.co/api/models/Qwen/Qwen3-8B');
    expect(spec.paramsB).toBe(8.5);
    expect(spec.activeParamsB).toBe(8.5);
    expect(spec.label).toBe('Qwen3-8B');
    expect(spec.hfRepo).toBe('Qwen/Qwen3-8B');
    expect(spec.sourceUrl).toBe('https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json');
  });

  it('throws a clear error when config fetch fails with HTTP 401', async () => {
    const { fn } = createMockFetch((url) => {
      if (url.includes('/raw/main/config.json')) {
        return { ok: false, status: 401, body: {} };
      }
      return { ok: true, body: {} };
    });

    await expect(fetchModelFromHuggingFace('Qwen/Qwen3-8B', fn)).rejects.toThrow(
      'Could not fetch config.json for Qwen/Qwen3-8B (HTTP 401). The repo may not exist, is private/gated (401/403), or has a different branch.',
    );
  });

  it('falls back to config estimate when HF API metadata fails with 500 or network error', async () => {
    const httpFail = createMockFetch((url) => {
      if (url.includes('/raw/main/config.json')) {
        return { ok: true, body: QWEN3_8B_CONFIG };
      }
      return { ok: false, status: 500 };
    });
    const fromHttpFail = await fetchModelFromHuggingFace('Qwen/Qwen3-8B', httpFail.fn);
    expect(fromHttpFail.paramsB).toBeCloseTo(8.19, 2);
    expect(fromHttpFail.hfRepo).toBe('Qwen/Qwen3-8B');

    const networkFail = createMockFetch((url) => {
      if (url.includes('/raw/main/config.json')) {
        return { ok: true, body: QWEN3_8B_CONFIG };
      }
      throw new Error('Network offline');
    });
    const fromNetworkFail = await fetchModelFromHuggingFace('Qwen/Qwen3-8B', networkFail.fn);
    expect(fromNetworkFail.paramsB).toBeCloseTo(8.19, 2);
  });

  it('uses fp8 tag hint only when quantization_config is absent', async () => {
    const { fn } = createMockFetch((url) => {
      if (url.includes('/raw/main/config.json')) {
        const noQuant = { ...QWEN3_8B_CONFIG } as Record<string, unknown>;
        return { ok: true, body: noQuant };
      }
      return { ok: true, body: { tags: ['fp8', 'safetensors'] } };
    });
    const spec = await fetchModelFromHuggingFace('org/model-fp8', fn);
    expect(spec.nativeFp8).toBe(true);
  });

  it('validates repo input before making any network requests', async () => {
    const { fn, urls } = createMockFetch(() => ({ ok: true, body: {} }));
    await expect(fetchModelFromHuggingFace('not-a-repo', fn)).rejects.toThrow(
      'Enter a Hugging Face repo ID like org/model-name or a huggingface.co/model URL',
    );
    expect(urls).toHaveLength(0);
  });
});

describe('buildCustomGpu', () => {
  const baseGpu = {
    label: 'RTX 6000 Ada · 48 GB',
    memoryGB: 48,
    bandwidthGBs: 960,
    bf16Tflops: 364.4,
    supportsFp8: true,
    nvlink: false,
    interconnectGBs: 32,
    maxPerNode: 8,
  };

  it('builds a valid GpuSpec with deterministic id independent of label', () => {
    const gpu = buildCustomGpu(baseGpu);
    expect(gpu.id.startsWith('custom-g-')).toBe(true);
    expect(gpu.label).toBe('RTX 6000 Ada · 48 GB');
    expect(gpu.vendor).toBe('NVIDIA');
    expect(gpu.memoryGB).toBe(48);
    expect(gpu.bandwidthGBs).toBe(960);
    expect(gpu.noteKey).toBeUndefined();

    expect(buildCustomGpu(baseGpu).id).toBe(gpu.id);
    expect(buildCustomGpu({ ...baseGpu, label: 'Renamed GPU' }).id).toBe(gpu.id);
    expect(buildCustomGpu({ ...baseGpu, label: '   ' }).label).toBe('Custom GPU');
  });

  it('changes id when hardware specs change and supports non-NVIDIA vendors', () => {
    const baseId = buildCustomGpu(baseGpu).id;
    expect(buildCustomGpu({ ...baseGpu, bandwidthGBs: 1200 }).id).not.toBe(baseId);
    expect(buildCustomGpu({ ...baseGpu, memoryGB: 80 }).id).not.toBe(baseId);

    const amd = buildCustomGpu({
      ...baseGpu,
      vendor: 'AMD',
      label: 'Instinct MI325X',
      memoryGB: 256,
      interconnectGBs: 0,
    });
    expect(amd.vendor).toBe('AMD');
    expect(amd.interconnectGBs).toBe(0);
    expect(buildCustomGpu({ ...baseGpu, vendor: 'Huawei' }).vendor).toBe('Huawei');
  });

  it('throws descriptive errors for invalid numeric fields and vendors', () => {
    expect(() => buildCustomGpu({ ...baseGpu, memoryGB: 0 })).toThrow(/memoryGB/);
    expect(() => buildCustomGpu({ ...baseGpu, memoryGB: -5 })).toThrow(/memoryGB/);
    expect(() => buildCustomGpu({ ...baseGpu, bandwidthGBs: NaN })).toThrow(/bandwidthGBs/);
    expect(() => buildCustomGpu({ ...baseGpu, bf16Tflops: Number.POSITIVE_INFINITY })).toThrow(
      /bf16Tflops/,
    );
    expect(() => buildCustomGpu({ ...baseGpu, interconnectGBs: -1 })).toThrow(/interconnectGBs/);
    expect(() => buildCustomGpu({ ...baseGpu, maxPerNode: 0 })).toThrow(/maxPerNode/);
    expect(() => buildCustomGpu({ ...baseGpu, maxPerNode: 65 })).toThrow(/maxPerNode/);
    expect(() => buildCustomGpu({ ...baseGpu, maxPerNode: 4.5 })).toThrow(/maxPerNode/);
    expect(() =>
      buildCustomGpu({
        ...baseGpu,
        vendor: 'Intel' as unknown as 'NVIDIA',
      }),
    ).toThrow(/vendor/);
  });
});
