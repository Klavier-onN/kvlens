import type { GpuSpec, GpuVendor, KvArchitecture, ModelSpec } from './hardware';

function isObjectRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isPositiveNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0;
}

function isPositiveInt(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0;
}

function describeValue(value: unknown): string {
  if (value === undefined) return 'undefined';
  try {
    const text = JSON.stringify(value);
    return text === undefined ? String(value) : text;
  } catch {
    return String(value);
  }
}

function requirePositiveInt(value: unknown, fieldName: string): number {
  if (!isPositiveInt(value)) {
    throw new Error(
      `Invalid or missing "${fieldName}" in model config: expected a positive integer, got ${describeValue(value)}.`,
    );
  }
  return value;
}

// FNV-1a 32-bit hash encoded in base36 for compact, deterministic custom IDs.
function hash36(input: string): string {
  let hash = 0x811c9dc5;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0).toString(36);
}

export function parseModelConfigJson(
  raw: string | Record<string, unknown>,
  options?: {
    label?: string;
    hfRepo?: string;
    sourceUrl?: string;
    exactParamsB?: number;
    nativeFp8Hint?: boolean;
  },
): ModelSpec {
  let root: unknown = raw;
  if (typeof raw === 'string') {
    try {
      root = JSON.parse(raw) as unknown;
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);
      throw new Error(`Invalid JSON: ${reason}`);
    }
  }

  if (!isObjectRecord(root)) {
    throw new Error(
      `Model config must be a JSON object, got ${describeValue(root)}. Paste the contents of a model's config.json.`,
    );
  }

  // Multimodal wrappers (e.g. Mistral3, Gemma3) nest text topology under text_config.
  let cfg: Record<string, unknown> = root;
  if (root.num_hidden_layers === undefined && isObjectRecord(root.text_config)) {
    cfg = { ...root.text_config };
    if (cfg.max_position_embeddings === undefined && root.max_position_embeddings !== undefined) {
      cfg.max_position_embeddings = root.max_position_embeddings;
    }
    if (cfg.quantization_config === undefined && root.quantization_config !== undefined) {
      cfg.quantization_config = root.quantization_config;
    }
  }

  const hasFullAttentionInterval =
    typeof cfg.full_attention_interval === 'number' &&
    Number.isFinite(cfg.full_attention_interval) &&
    cfg.full_attention_interval > 1;
  const hasLinearKeyFields =
    (cfg.linear_num_key_heads !== undefined && cfg.linear_num_key_heads !== null) ||
    (cfg.linear_key_head_dim !== undefined && cfg.linear_key_head_dim !== null);
  if (hasFullAttentionInterval || hasLinearKeyFields) {
    throw new Error(
      'Hybrid linear/full attention configs are not supported yet because KV cache varies by layer. Use a full-attention or MLA model config.',
    );
  }

  const layers = requirePositiveInt(cfg.num_hidden_layers, 'num_hidden_layers');
  const hiddenSize = requirePositiveInt(cfg.hidden_size, 'hidden_size');
  const attnHeads = requirePositiveInt(cfg.num_attention_heads, 'num_attention_heads');

  const isMla = isPositiveNumber(cfg.kv_lora_rank);
  let kvHeads: number;
  if (cfg.num_key_value_heads === undefined || cfg.num_key_value_heads === null) {
    kvHeads = attnHeads;
  } else if (isMla) {
    kvHeads = isPositiveNumber(cfg.num_key_value_heads)
      ? Math.round(cfg.num_key_value_heads)
      : attnHeads;
  } else {
    kvHeads = requirePositiveInt(cfg.num_key_value_heads, 'num_key_value_heads');
  }

  if (!isMla && attnHeads % kvHeads !== 0) {
    throw new Error(
      `Invalid attention configuration: num_attention_heads (${attnHeads}) is not divisible by num_key_value_heads (${kvHeads}). Set num_key_value_heads to a divisor of num_attention_heads.`,
    );
  }

  const architecture: KvArchitecture = isMla
    ? 'mla'
    : kvHeads === attnHeads
      ? 'mha'
      : 'gqa';

  const qkRopeHeadDim = isPositiveNumber(cfg.qk_rope_head_dim) ? cfg.qk_rope_head_dim : 64;
  const qkNopeHeadDim = isPositiveNumber(cfg.qk_nope_head_dim)
    ? cfg.qk_nope_head_dim
    : isPositiveNumber(cfg.v_head_dim)
      ? cfg.v_head_dim
      : 128;
  const vHeadDim = isPositiveNumber(cfg.v_head_dim) ? cfg.v_head_dim : 128;

  let headDim: number;
  if (isPositiveInt(cfg.head_dim)) {
    headDim = cfg.head_dim;
  } else if (isMla) {
    headDim = isPositiveInt(cfg.v_head_dim)
      ? cfg.v_head_dim
      : isPositiveInt(cfg.qk_nope_head_dim)
        ? cfg.qk_nope_head_dim
        : 128;
  } else {
    headDim = Math.round(hiddenSize / attnHeads);
  }
  if (!Number.isInteger(headDim) || headDim <= 0) {
    throw new Error(
      `Invalid head dimension (${describeValue(cfg.head_dim)}): head_dim must resolve to a positive integer (check hidden_size and num_attention_heads).`,
    );
  }

  const hasRouted = isPositiveNumber(cfg.n_routed_experts);
  const hasNumExperts = isPositiveNumber(cfg.num_experts);
  const isMoe = hasRouted || hasNumExperts;
  const numExperts = isMoe
    ? Math.max(1, Math.round(hasRouted ? (cfg.n_routed_experts as number) : (cfg.num_experts as number)))
    : 0;
  const rawTopK = isPositiveNumber(cfg.num_experts_per_tok) ? cfg.num_experts_per_tok : 1;
  const topK = isMoe ? Math.min(numExperts, Math.max(1, Math.round(rawTopK))) : 1;

  // Config-based parameter estimate (pure math; no tokenizer or weight index needed).
  const vocabSize = isPositiveInt(cfg.vocab_size) ? cfg.vocab_size : 32000;
  const embeddingParams = vocabSize * hiddenSize;
  const lmHeadParams = cfg.tie_word_embeddings === true ? 0 : vocabSize * hiddenSize;

  let attnParamsPerLayer = 0;
  if (isMla) {
    const kvLoraRank = cfg.kv_lora_rank as number;
    // MLA attention estimate: low-rank Q (when q_lora_rank exists, else direct), compressed KV down/up, and O projection.
    const qParams =
      isPositiveNumber(cfg.q_lora_rank)
        ? hiddenSize * cfg.q_lora_rank + cfg.q_lora_rank * attnHeads * (qkNopeHeadDim + qkRopeHeadDim)
        : hiddenSize * attnHeads * (qkNopeHeadDim + qkRopeHeadDim);
    const kvDownParams = hiddenSize * (kvLoraRank + qkRopeHeadDim);
    const kvUpParams = kvLoraRank * attnHeads * (qkNopeHeadDim + vHeadDim);
    const oParams = attnHeads * vHeadDim * hiddenSize;
    attnParamsPerLayer = qParams + kvDownParams + kvUpParams + oParams;
  } else {
    // GQA/MHA: Q + K + V + O linear projections (ignoring small bias terms).
    const qParams = hiddenSize * attnHeads * headDim;
    const kParams = hiddenSize * kvHeads * headDim;
    const vParams = hiddenSize * kvHeads * headDim;
    const oParams = attnHeads * headDim * hiddenSize;
    attnParamsPerLayer = qParams + kParams + vParams + oParams;
  }

  const intermediateSize = isPositiveInt(cfg.intermediate_size)
    ? cfg.intermediate_size
    : 4 * hiddenSize;
  const moeInter = isPositiveNumber(cfg.moe_intermediate_size)
    ? cfg.moe_intermediate_size
    : intermediateSize;
  const fullMlpParams = 3 * hiddenSize * intermediateSize;
  const singleExpertMlpParams = 3 * hiddenSize * moeInter;
  const routedMlpParams = numExperts * singleExpertMlpParams;

  let sharedMlpParams = 0;
  if (isPositiveNumber(cfg.shared_expert_intermediate_size)) {
    sharedMlpParams = 3 * hiddenSize * cfg.shared_expert_intermediate_size;
  } else if (isPositiveNumber(cfg.n_shared_experts)) {
    sharedMlpParams = Math.round(cfg.n_shared_experts) * singleExpertMlpParams;
  }

  const firstKDenses =
    typeof cfg.first_k_dense_replace === 'number' &&
    Number.isInteger(cfg.first_k_dense_replace) &&
    cfg.first_k_dense_replace >= 0
      ? cfg.first_k_dense_replace
      : 0;
  const mlpOnlySet = new Set<number>(
    Array.isArray(cfg.mlp_only_layers)
      ? cfg.mlp_only_layers.filter((v): v is number => typeof v === 'number' && Number.isInteger(v) && v >= 0)
      : [],
  );
  const decoderSparseStep =
    typeof cfg.decoder_sparse_step === 'number' &&
    Number.isInteger(cfg.decoder_sparse_step) &&
    cfg.decoder_sparse_step > 1
      ? cfg.decoder_sparse_step
      : 1;

  const isDenseLayer = (index: number): boolean => {
    if (!isMoe) return true;
    if (index < firstKDenses) return true;
    if (mlpOnlySet.has(index)) return true;
    // Every decoder_sparse_step-th (1-indexed) layer is MoE; the rest are dense.
    if (decoderSparseStep > 1) return (index + 1) % decoderSparseStep !== 0;
    return false;
  };

  let totalMlpParams = 0;
  let activeMlpParams = 0;
  for (let i = 0; i < layers; i++) {
    if (isDenseLayer(i)) {
      totalMlpParams += fullMlpParams;
      activeMlpParams += fullMlpParams;
    } else {
      totalMlpParams += routedMlpParams + sharedMlpParams;
      activeMlpParams += topK * singleExpertMlpParams + sharedMlpParams;
    }
  }

  const totalAttnParams = layers * attnParamsPerLayer;
  const totalConfigParams = embeddingParams + lmHeadParams + totalAttnParams + totalMlpParams;
  // Active non-embedding parameters plus lm_head (input embeddings are looked up, not matrix-multiplied per token).
  const activeConfigParams = lmHeadParams + totalAttnParams + activeMlpParams;

  const hasExactParams =
    options?.exactParamsB !== undefined &&
    Number.isFinite(options.exactParamsB) &&
    options.exactParamsB > 0;

  const paramsB = hasExactParams
    ? Number((options.exactParamsB as number).toFixed(2))
    : Math.max(0.1, Number((totalConfigParams / 1e9).toFixed(2)));

  let activeParamsB: number;
  if (!isMoe) {
    activeParamsB = paramsB;
  } else if (hasExactParams) {
    const activeFraction = totalConfigParams > 0 ? activeConfigParams / totalConfigParams : 1;
    const scaled = paramsB * activeFraction;
    activeParamsB = Number(Math.min(paramsB, Math.max(0.05 * paramsB, scaled)).toFixed(2));
  } else {
    activeParamsB = Math.min(paramsB, Math.max(0.1, Number((activeConfigParams / 1e9).toFixed(2))));
  }

  const maxContext = isPositiveNumber(cfg.max_position_embeddings)
    ? Math.round(cfg.max_position_embeddings)
    : 32768;

  const quantConfig = isObjectRecord(cfg.quantization_config) ? cfg.quantization_config : undefined;
  const nativeFp8 =
    options?.nativeFp8Hint === true ||
    quantConfig?.quant_method === 'fp8' ||
    quantConfig?.fmt === 'e4m3';

  const hfRepo = options?.hfRepo?.trim() ?? '';
  const repoName = hfRepo
    ? (hfRepo.replace(/\/+$/, '').split('/').filter(Boolean).pop() ?? '')
    : '';
  const fallbackLabel = `Custom ${layers}L ${isMoe ? 'MoE ' : ''}${architecture === 'mla' ? 'MLA ' : ''}${paramsB.toFixed(1)}B`;
  const label = options?.label?.trim() || repoName || fallbackLabel;
  const sourceUrl =
    options?.sourceUrl?.trim() ||
    (hfRepo ? `https://huggingface.co/${hfRepo}/blob/main/config.json` : '');

  // Canonical structural fingerprint (excludes label/hfRepo so renaming does not invalidate calibration).
  const canonical = [
    architecture,
    layers,
    hiddenSize,
    attnHeads,
    kvHeads,
    headDim,
    isMla ? (cfg.kv_lora_rank as number) : 0,
    isMla ? qkRopeHeadDim : 0,
    isMoe ? numExperts : 0,
    topK,
    isMoe ? 1 : 0,
    paramsB,
    activeParamsB,
    maxContext,
    nativeFp8 ? 1 : 0,
  ].join('|');

  const spec: ModelSpec = {
    id: `custom-m-${hash36(canonical)}`,
    label,
    hfRepo,
    paramsB,
    activeParamsB,
    isMoe,
    nativeFp8,
    architecture,
    layers,
    hiddenSize,
    attnHeads,
    kvHeads,
    headDim,
    maxContext,
    sourceUrl,
  };
  if (isMla) {
    spec.kvLoraRank = cfg.kv_lora_rank as number;
    spec.qkRopeHeadDim = qkRopeHeadDim;
  }
  return spec;
}

export function normalizeHfRepoInput(input: string): string {
  const fail = (): never => {
    throw new Error('Enter a Hugging Face repo ID like org/model-name or a huggingface.co/model URL');
  };

  if (typeof input !== 'string') return fail();
  let text = input.trim();
  if (!text) return fail();

  // Strip protocol/host (with or without scheme) and query/fragment suffixes.
  text = text.replace(/^(?:https?:\/\/)?(?:www\.)?huggingface\.co\//i, '');
  text = text.split(/[?#]/)[0];
  text = text.split(/\/(?:tree|blob|resolve|raw)\//i)[0].replace(/\/+$/, '');

  if (!/^[^/\s]+\/[^/\s]+$/.test(text)) return fail();
  const [org, name] = text.split('/');
  if (org === '.' || name === '.' || org.includes('..') || name.includes('..')) return fail();
  return text;
}

export async function fetchModelFromHuggingFace(
  input: string,
  fetchImpl?: typeof fetch,
): Promise<ModelSpec> {
  const repo = normalizeHfRepoInput(input);
  const f = fetchImpl ?? fetch;

  const configUrl = `https://huggingface.co/${repo}/raw/main/config.json`;
  const apiUrl = `https://huggingface.co/api/models/${repo}`;

  const configPromise = (async () => {
    try {
      return { response: await f(configUrl), error: undefined as unknown };
    } catch (error) {
      return { response: null, error };
    }
  })();

  // Metadata is best-effort: HTTP errors or network failures fall back to config-only estimates.
  const apiPromise = (async (): Promise<Record<string, unknown> | null> => {
    try {
      const res = await f(apiUrl);
      if (!res.ok) return null;
      const data: unknown = await res.json();
      return isObjectRecord(data) ? data : null;
    } catch {
      return null;
    }
  })();

  const [configResult, apiJson] = await Promise.all([configPromise, apiPromise]);

  if (!configResult.response) {
    const reason =
      configResult.error instanceof Error ? configResult.error.message : String(configResult.error);
    throw new Error(
      `Could not fetch config.json for ${repo} (${reason}). Check your network connection or CORS settings and try again.`,
    );
  }

  if (!configResult.response.ok) {
    const status = configResult.response.status;
    throw new Error(
      `Could not fetch config.json for ${repo} (HTTP ${status}). The repo may not exist, is private/gated (401/403), or has a different branch.`,
    );
  }

  let configObj: unknown;
  try {
    configObj = await configResult.response.json();
  } catch (err) {
    const reason = err instanceof Error ? err.message : String(err);
    throw new Error(`Invalid JSON: ${reason}`);
  }

  const safetensors =
    apiJson && isObjectRecord(apiJson.safetensors) ? apiJson.safetensors : undefined;
  // Pass safetensors.total directly; for DeepSeek-MoE models with an extra MTP layer
  // (num_nextn_predict_layers), that single extra layer is <0.2% of total parameters.
  const exactParamsB =
    safetensors &&
    typeof safetensors.total === 'number' &&
    Number.isFinite(safetensors.total) &&
    safetensors.total > 0
      ? safetensors.total / 1e9
      : undefined;

  const quantConfig =
    isObjectRecord(configObj) && isObjectRecord(configObj.quantization_config)
      ? configObj.quantization_config
      : undefined;
  const qMethod = quantConfig?.quant_method;
  const hasFp8Tag =
    apiJson && Array.isArray(apiJson.tags) ? apiJson.tags.includes('fp8') : false;
  // Trust config quantization_config first; only use the HF 'fp8' tag when no explicit quantization block exists.
  const nativeFp8Hint = hasFp8Tag && !quantConfig && qMethod !== 'bf16';

  return parseModelConfigJson(configObj as Record<string, unknown>, {
    label: repo.split('/')[1],
    hfRepo: repo,
    sourceUrl: `https://huggingface.co/${repo}/blob/main/config.json`,
    exactParamsB,
    nativeFp8Hint,
  });
}

export function buildCustomGpu(input: {
  label: string;
  vendor?: GpuVendor;
  memoryGB: number;
  bandwidthGBs: number;
  bf16Tflops: number;
  supportsFp8: boolean;
  nvlink: boolean;
  interconnectGBs: number;
  maxPerNode: number;
}): GpuSpec {
  const label =
    typeof input.label === 'string' && input.label.trim() ? input.label.trim() : 'Custom GPU';

  const vendor = input.vendor ?? 'NVIDIA';
  if (vendor !== 'NVIDIA' && vendor !== 'AMD' && vendor !== 'Huawei') {
    throw new Error(
      `Invalid GPU vendor (${describeValue(vendor)}). Choose "NVIDIA", "AMD", or "Huawei".`,
    );
  }

  const requirePositiveField = (value: number, field: string, labelText: string, unit: string): void => {
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      throw new Error(
        `${labelText} (${field}) must be a finite number greater than 0 ${unit}, got ${describeValue(value)}.`,
      );
    }
  };

  requirePositiveField(input.memoryGB, 'memoryGB', 'GPU memory capacity', 'GB');
  requirePositiveField(input.bandwidthGBs, 'bandwidthGBs', 'GPU memory bandwidth', 'GB/s');
  requirePositiveField(input.bf16Tflops, 'bf16Tflops', 'GPU BF16 compute throughput', 'TFLOPS');

  if (
    typeof input.interconnectGBs !== 'number' ||
    !Number.isFinite(input.interconnectGBs) ||
    input.interconnectGBs < 0
  ) {
    throw new Error(
      `GPU interconnect bandwidth (interconnectGBs) must be a finite number greater than or equal to 0 GB/s, got ${describeValue(input.interconnectGBs)}.`,
    );
  }

  if (
    typeof input.maxPerNode !== 'number' ||
    !Number.isInteger(input.maxPerNode) ||
    input.maxPerNode < 1 ||
    input.maxPerNode > 64
  ) {
    throw new Error(
      `Max GPUs per node (maxPerNode) must be an integer between 1 and 64, got ${describeValue(input.maxPerNode)}.`,
    );
  }

  const supportsFp8 = input.supportsFp8 === true;
  const nvlink = input.nvlink === true;

  // Hash physical spec fields only (not label) so renaming a custom GPU keeps calibration fingerprints matching.
  const canonical = [
    vendor,
    input.memoryGB,
    input.bandwidthGBs,
    input.bf16Tflops,
    supportsFp8 ? 1 : 0,
    nvlink ? 1 : 0,
    input.interconnectGBs,
    input.maxPerNode,
  ].join('|');

  return {
    id: `custom-g-${hash36(canonical)}`,
    label,
    vendor,
    memoryGB: input.memoryGB,
    bandwidthGBs: input.bandwidthGBs,
    bf16Tflops: input.bf16Tflops,
    supportsFp8,
    nvlink,
    interconnectGBs: input.interconnectGBs,
    maxPerNode: input.maxPerNode,
  };
}
