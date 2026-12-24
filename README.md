# KVLens

**Interactive LLM inference simulator, private GPU capacity planner, and OpenAI-compatible benchmark calibrator — in one open-source workbench.**

[![Deploy to GitHub Pages](https://github.com/Klavier-onN/kvlens/actions/workflows/deploy-pages.yml/badge.svg)](https://github.com/Klavier-onN/kvlens/actions/workflows/deploy-pages.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-brightgreen)](LICENSE)

**[Try it live](https://klavier-onn.github.io/kvlens/)** — no install, no backend, runs entirely in your browser.

![KVLens demo](docs/demo.gif)

## Why KVLens?

Picking a GPU layout for private LLM deployment usually means spreadsheet guesswork, while understanding why TTFT or TPOT spikes under load requires digging through engine internals. KVLens connects three steps in one loop:

1. **Simulate** — watch continuous batching, Paged KV blocks, prefix caching, chunked prefill, and recompute preemption play out live on an interactive KV block tapestry.
2. **Plan** — compare TP/DP layouts across VRAM headroom, KV pool capacity, sustainable QPS, and TTFT/TPOT SLOs for models from Qwen2.5 and Llama to MLA-based DeepSeek-V3. Copy ready-to-run vLLM and SGLang launch commands.
3. **Calibrate** — run a zero-dependency Python CLI against any OpenAI-compatible server, drop the JSON report back into the UI, and calibrate memory-bandwidth efficiency and MFU so estimates match your real kernels.

## Quick start

### Web workbench (zero backend)

```bash
npm install
npm run dev
```

Build static files for GitHub Pages, Cloudflare Pages, or any static host:

```bash
npm run build   # outputs to dist/
```

### Benchmark CLI (Python standard library only)

Run directly from the repo without installing anything:

```bash
PYTHONPATH=bench/src python3 -m kvlens \
  --url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen2.5-32B-Instruct \
  --concurrency 1,4,8,16,32,64 \
  --requests 64 \
  --input-tokens 1024 \
  --output-tokens 256 \
  --hardware-note "4x L40S TP=2" \
  --out kvlens-results.json
```

Or install it (`pip install ./bench`) and run `kvlens-bench`. It streams requests, measures TTFT, ITL, and TPOT percentiles, and writes both `kvlens-results.json` and a self-contained offline HTML report. Drop the JSON into the **Calibration** tab to fit efficiency parameters.

## Features

- **Live scheduler simulation**: Poisson and burst traffic, shared-prefix templates, recompute preemption, adjustable `max_num_batched_tokens` and `max_num_seqs`, five scenario presets including KV-pressure preemption.
- **Model-aware memory math**: GQA and MLA (latent KV and replication behavior), BF16/FP8/INT8/INT4 weight quants, FP8 KV cache, cross-node TP and KV-head divisibility warnings.
- **Closed-loop calibration**: TPOT and TTFT prediction curves are fitted against your measured concurrency sweep and written back to the planner, not just plotted.
- **Honest reporting**: synthetic sample data is explicitly labeled, model specs link to official `config.json` sources, and estimates are clearly marked as planning models.
- **Bilingual UI**: 中文 / English toggle.

## Model & GPU data provenance

Model topology parameters (layers, KV heads, head dim, MLA ranks) come from official Hugging Face `config.json` files linked in the UI. GPU specs come from vendor datasheets. To contribute support for a new model or GPU, add an entry with its source URL in `src/data/hardware.ts`.

## Project layout

```
src/engine/    Discrete-event simulator, Roofline planner, benchmark calibration
src/views/     Simulator, Capacity Planner, and Calibration workbenches
src/components/Charts, controls, and the KV block canvas
bench/         Zero-dependency Python benchmark CLI (kvlens-bench)
```

## Tests

```bash
npm test           # engine unit tests (Vitest)
npm run bench:test # Python CLI tests (stdlib unittest)
```

Every push to `main` runs tests and deploys the static site to GitHub Pages (see `.github/workflows/deploy-pages.yml`).

## Disclaimer

Estimates use Roofline-style memory/bandwidth models and discrete-event simulation. They are for capacity planning and education, not a substitute for benchmarking on your target hardware.

## License

[MIT](LICENSE)
