# KVLens

**Interactive LLM inference simulator, private GPU capacity planner, and OpenAI-compatible benchmark calibrator in one open-source workbench.**

[![Deploy to GitHub Pages](https://github.com/Klavier-onN/kvlens/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/Klavier-onN/kvlens/actions/workflows/deploy-pages.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-brightgreen)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.2.0-blue)](https://github.com/Klavier-onN/kvlens/releases)

**[Try it live](https://klavier-onn.github.io/kvlens/)**: no install, no backend, runs entirely in your browser.

![KVLens demo](docs/demo.gif)

## Why KVLens?

Picking a GPU layout for private LLM deployment usually means spreadsheet guesswork, while understanding why TTFT or TPOT spikes under load requires digging through engine internals. KVLens connects three steps in one loop:

1. **Simulate**: watch continuous batching, Paged KV blocks, prefix caching, token-budget chunked prefill, and recompute preemption play out live on an interactive KV block tapestry.
2. **Plan**: compare TP/DP layouts across VRAM headroom, KV pool capacity, sustainable QPS, and TTFT/TPOT SLOs. Copy ready-to-run vLLM and SGLang launch commands.
3. **Calibrate**: run a zero-dependency Python CLI against any OpenAI-compatible server, drop the JSON report back into the UI, and calibrate bandwidth efficiency and MFU as reusable, topology-bound profiles.

## Quick start

### Web workbench (zero backend)

```bash
npm ci
npm run dev
```

Build static files for GitHub Pages, Cloudflare Pages, or any static host:

```bash
npm run build   # outputs to dist/
```

### Benchmark CLI (Python standard library only)

Closed-loop concurrency sweep (default when neither `--concurrency` nor `--qps` is passed: `1,4,8,16,32,64`):

```bash
PYTHONPATH=bench/src python3 -m kvlens \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen2.5-32B-Instruct \
  --concurrency 1,4,8,16,32,64 \
  --requests 64 \
  --input-tokens 1024 \
  --output-tokens 256 \
  --hardware-note "2x L40S TP=2" \
  --out kvlens-results.json
```

Open-loop Poisson arrival sweep (`--qps` is mutually exclusive with `--concurrency`):

```bash
PYTHONPATH=bench/src python3 -m kvlens \
  --url http://127.0.0.1:8000/v1 \
  --model deepseek-ai/DeepSeek-R1 \
  --qps 2,5,10,20,40 \
  --requests 64 \
  --output-tokens 256 \
  --hardware-note "8x B200 TP=8" \
  --out kvlens-openloop.json
```

Or install the package (`pip install ./bench`, version `0.2.0`) and run `kvlens-bench` or `kvlens`. Both stream requests, ignore SSE keep-alive comments, measure TTFT / ITL / TPOT percentiles, and write `kvlens-results.json` plus a self-contained offline HTML report (`--no-html` to skip HTML, `--md` for Markdown).

## Report schema v2 and reasoning TTFT

The CLI emits `kvlens.benchmark/v2` and separates reasoning from answer latency:

- `ttftFirstMs`: time from request start to the **first generated token** (either `content` or `reasoning_content` / `reasoning`).
- `ttftMs`: time to the **first non-empty answer `content` token**. For non-reasoning models it equals `ttftFirstMs`; if a stream emits only reasoning tokens it falls back to `ttftFirstMs`. This keeps thinking time visible instead of mixing it into prefill TTFT.
- `reasoningTokens` / `answerTokens` (per-request summaries) and `reasoningTokensTotal`: how much thinking happened before the answer.
- `mode`: `'closed-loop'` or `'open-loop'`. Open-loop levels dispatch requests at Poisson intervals from a single non-blocking scheduler without waiting for completions, record `offeredQps` alongside achieved `rps`, and store peak in-flight requests in `concurrency`.

**Backward compatibility**: the UI's `parseBenchmarkReport` accepts both `kvlens.benchmark/v1` and `v2`. For `v1` files, `ttftMs` is treated as first-token TTFT and levels default to `closed-loop` mode.

## Unified physics and fingerprint-bound calibration profiles

### One shared forward-pass physics module

Both the capacity planner and the discrete-event simulator call `src/engine/physics.ts` for step/pass timing:

- **Roofline body**: HBM weight reads once per forward pass (MoE expert touch rises with batch tokens) plus KV reads/writes versus compute FLOPs, `max(memMs, computeMs)`.
- **TP communication (alpha-beta ring AllReduce)**: `2 * layers` AllReduces per forward pass, each with `ringSteps * alpha` startup latency plus `(2*(tp-1)/tp) * messageBytes / linkBandwidth` transfer time. No empirical `0.15` or `0.1` TP multipliers.
- **Chunked prefill by real token budget**: `max_num_batched_tokens` sized passes mix prompt chunks and decode sequences into one shared pass (weights amortized, no `0.75` hard-coded discount), whereas non-chunked prefill runs monolithic passes with prefill-priority decode stalls.

### Calibration profiles bound to fingerprints

Calibration never silently overwrites global efficiency numbers. Saving a calibration stores a `CalibrationProfile` keyed by fingerprint:

```
${modelId}:${gpuId}:${quantId}:kv${kvBytes}:tp${tp}
```

- **Planner**: each TP candidate uses the profile only if its exact fingerprint matches (`candidate.calibrated`); switching from a calibrated TP=2 to TP=4 shows an informational notice instead of applying TP=2's fit.
- **Simulator**: applies the profile for the currently selected `simOptions.tp` and shows a badge in the lens header only on match.
- **Persistence**: profiles are stored in `localStorage` under `kvlens.calibrationProfiles` and can be removed per fingerprint or reset to baseline defaults. Clicking **Apply → Open capacity planner** jumps straight to the calibrated TP.

## Custom models and GPUs

- **Paste Hugging Face `config.json`** in the Planner model panel or **fetch by repo ID / URL** (for example `Qwen/Qwen3-8B` or `https://huggingface.co/Qwen/Qwen3-8B`, fetched client-side from `huggingface.co` CORS endpoints plus HF API `safetensors.total` exact parameter counts).
- Auto-detects **GQA, MHA, and MLA** (`kv_lora_rank`, `qk_rope_head_dim`), **MoE** routed and shared experts (`n_routed_experts` / `num_experts`, `n_shared_experts`, `moe_intermediate_size`, `first_k_dense_replace`), native FP8 `quantization_config`, and unwraps multimodal `text_config`. Hybrid linear/full-attention models whose KV cache varies by layer are explicitly rejected with a clear explanation rather than modeled incorrectly.
- **Custom GPUs**: enter memory GB, HBM bandwidth, BF16 TFLOPS, interconnect link bandwidth, vendor, max cards per node, and FP8/NVLink capabilities.
- Custom specs get deterministic content-hashed IDs (`custom-m-...`, `custom-g-...`), so changing a model layer count or GPU bandwidth naturally changes its calibration fingerprint.

## URL sharing

The topbar **Share link** button copies a URL that encodes the full workbench state (active tab, model/GPU/quant/KV selection, workload and SLO sliders, planner options, simulator options, and custom model/GPU specs themselves in compact base64url parameters). URLs update with a debounced `history.replaceState` and restore on load or browser back/forward.

Defaults are omitted for compactness, and bare links stay clean and compatible: `/?tab=planner`, `/?tab=benchmark`, or `/?tab=simulator`.

## Example report library

Four sample JSON files live in `examples/reports/` and can be loaded directly from the **Example report library** dropdown on the Benchmark tab (or imported into your own runs):

| File | Topology | Load mode |
| --- | --- | --- |
| `l40s-qwen25-32b-closed.json` | Qwen2.5-32B FP8 on 2× L40S (TP=2) | Closed-loop concurrency |
| `h100-qwen3-32b-closed.json` | Qwen3-32B FP8 on 2× H100 SXM (TP=2) | Closed-loop concurrency |
| `b200-deepseek-r1-closed.json` | DeepSeek-R1 FP8 MLA MoE on 8× B200 SXM (TP=8) | Closed-loop concurrency |
| `mi300x-qwen3-30b-openloop.json` | Qwen3-30B-A3B MoE on 2× MI300X (TP=2) | Open-loop QPS including overload saturation |

**Honesty note**: all bundled examples are generated from the shared physics model and carry `"synthetic": true` with an explicit hardware note. The app labels them **Synthetic sample (not real measurements)** in both Chinese and English and never presents them as real GPU measurements. Live CLI runs on your hardware carry `"synthetic": false` and show **Measured report**.

## Model & GPU data provenance

Built-in model topology (layers, KV heads, head dim, MLA ranks, parameter counts, max context) comes from official Hugging Face `config.json` files and model cards linked in the UI. Built-in GPU specs come from vendor datasheets and architecture whitepapers, with official `sourceUrl` links shown in the Planner command notes.

Built-in library (13 models, 11 GPUs):

- **Models**: Qwen2.5-7B, Qwen2.5-32B, Qwen2.5-72B, Llama-3.1-8B, Llama-3.3-70B, DeepSeek-R1-Distill-Qwen-32B, DeepSeek-V3-0324, plus **Qwen3-4B**, **Qwen3-8B**, **Qwen3-32B**, **Qwen3-30B-A3B** (MoE, 3.3B active), **Qwen3-235B-A22B** (MoE, 22B active), and **DeepSeek-R1** (671B MLA MoE, native FP8).
- **GPUs**: H100 SXM, H200 SXM, H20 96GB, A100 80GB, A100 40GB, L40S, RTX 4090, plus:
  - **NVIDIA B200 SXM · 180 GB**: 7,700 GB/s HBM3e (HGX B200 per-GPU spec), 2,250 TFLOPS dense BF16, NVLink 5 1,800 GB/s bidirectional aggregate. Source: [NVIDIA HGX](https://www.nvidia.com/en-us/data-center/hgx/) and [Blackwell datasheet](https://dam-cdn.nvd.orangelogic.com/AssetLink/y441155802qub41q118b2852i557jem5.pdf).
  - **NVIDIA RTX 5090 · 32 GB**: 1,792 GB/s GDDR7, 209.5 TFLOPS dense BF16 (FP32 accumulate, per [Blackwell GeForce whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf) Table 3; 419 TFLOPS is FP16-accumulate/sparse), no NVLink.
  - **Huawei Ascend 910B2 · 64 GB**: 1,600 GB/s HBM2e, 376 TFLOPS vendor FP16/BF16 headline (~354 TFLOPS pure Cube matrix peak), no native FP8, HCCS links (56 GB/s bidirectional per peer). Source: [Huawei Ascend Atlas 800T A2](https://www.hiascend.com/hardware/ai-server?tag=900A2).
  - **AMD Instinct MI300X · 192 GB**: 5,300 GB/s HBM3, 1,307.4 TFLOPS dense BF16, native FP8, Infinity Fabric 128 GB/s bidirectional per peer (7 links, 896 GB/s aggregate). Source: [AMD MI300X](https://www.amd.com/en/products/accelerators/instinct/mi300/mi300x.html).

To add more models or GPUs permanently, append entries with `sourceUrl` in `src/data/hardware.ts`.

## Project layout

```
src/engine/       physics.ts (shared Roofline + alpha-beta TP model), simulator.ts, planner.ts,
                  benchmark.ts (v1/v2 + closed/open-loop fit), calibrationProfile.ts, urlState.ts
src/data/         hardware.ts (built-in catalog), customSpec.ts (HF config.json & custom GPU parser),
                  exampleReports.ts
src/views/        SimulatorView, PlannerView, BenchmarkView
src/components/   Charts, controls, and the KV block canvas
bench/            Zero-dependency Python benchmark CLI (kvlens / kvlens-bench)
examples/reports/ Four bundled example reports (explicitly synthetic)
tests/e2e/        Browser end-to-end suite (puppeteer-core + local OpenAI-compatible mock)
```

## Tests and CI

```bash
npm test           # 73 Vitest unit tests: engine, physics, calibration fingerprints, customSpec, URL state
npm run bench:test # 20 Python unittest tests (stdlib only, zero pip install required)
npm run test:e2e   # builds dist/ and runs browser E2E against production preview
```

E2E details:

- Auto-detects Chrome/Chromium (`PUPPETEER_EXECUTABLE_PATH` overrides everything; checks macOS Chrome and Linux `/usr/bin/google-chrome`, `/usr/bin/chromium`, etc.).
- Starts its own ephemeral OpenAI-compatible SSE mock server (including reasoning and SSE keep-alive cases) and a production `vite preview` server on a free local port; puts temporary files in `os.tmpdir()` and cleans everything up.
- Set `BASE_URL=https://klavier-onn.github.io/kvlens/` to run the same E2E suite against a deployed site.

GitHub Actions (`.github/workflows/deploy-pages.yml`) runs three stages on every push to `main`: `build` (Vitest + Python unittests + production build + Pages artifact), `e2e` (Chrome E2E on `ubuntu-latest`), and `deploy` (Pages deploy gated on **both** `build` and `e2e`).

## Bilingual UI and disclaimer

The interface and benchmark CLI switch cleanly between 中文 and English.

Estimates use Roofline-style bandwidth/compute models, alpha-beta collective models, queueing theory, and discrete-event simulation. They are for capacity planning and education, not a substitute for benchmarking on your target hardware.

## License

[MIT](LICENSE)
