from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .report import build_report, render_html_report, render_markdown_report
from .runner import (
    redact_url,
    resolve_chat_completions_url,
    run_concurrency_level,
    run_open_loop_level,
)


def parse_concurrency_list(raw: str) -> List[int]:
    values: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            n = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid concurrency value: {part}") from exc
        if n < 1:
            raise argparse.ArgumentTypeError("Concurrency must be >= 1")
        if n not in values:
            values.append(n)
    if not values:
        raise argparse.ArgumentTypeError("Provide at least one concurrency level")
    return sorted(values)


def parse_qps_list(raw: str) -> List[float]:
    values: List[float] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            q = float(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid QPS value: {part}") from exc
        if not math.isfinite(q) or q <= 0:
            raise argparse.ArgumentTypeError(f"QPS must be a positive number (> 0): {part}")
        values.append(q)
    if not values:
        raise argparse.ArgumentTypeError("Provide at least one QPS level")
    return sorted(set(values))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvlens-bench",
        description="Zero-dependency OpenAI-compatible streaming benchmark for KVLens.",
        epilog=(
            "Examples:\n"
            "  kvlens-bench --url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-32B-Instruct\n"
            "  kvlens-bench --url http://localhost:30000/v1 --model my-model --concurrency 1,8,32,128 "
            "--requests 128 --input-tokens 2048 --output-tokens 512 --hardware-note '2x L40S TP=2'\n"
            "  kvlens-bench --url http://localhost:8000/v1 --model my-model --qps 2,5,10,20 "
            "--requests 64 --output-tokens 256\n"
            "  kvlens-bench --model qwen3 --extra-body '{\"chat_template_kwargs\":{\"enable_thinking\":false}}'\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1", help="OpenAI-compatible base URL (/v1) or full /chat/completions URL")
    parser.add_argument("--model", required=True, help="Model name or served-model-name on the endpoint")
    parser.add_argument("--concurrency", default=None, type=parse_concurrency_list, help="Comma-separated concurrency levels for closed-loop load (default: 1,4,8,16,32,64; mutually exclusive with --qps)")
    parser.add_argument("--qps", default=None, type=parse_qps_list, help="Comma-separated open-loop Poisson arrival rate levels in requests/sec, e.g. '5,10,20' (mutually exclusive with --concurrency)")
    parser.add_argument("--requests", type=int, default=64, help="Measured requests per concurrency/QPS level (default: 64)")
    parser.add_argument("--warmup", type=int, default=4, help="Warmup requests before measuring each level (default: 4)")
    parser.add_argument("--input-tokens", type=int, default=1024, help="Target prompt token count (default: 1024)")
    parser.add_argument("--output-tokens", type=int, default=256, help="max_tokens per request (default: 256)")
    parser.add_argument("--shared-prefix-tokens", type=int, default=0, help="Shared prefix tokens across prompts for prefix-cache tests (default: 0)")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0)")
    parser.add_argument("--timeout", type=float, default=300.0, help="Per-request timeout in seconds (default: 300)")
    parser.add_argument("--api-key", default=None, help="Bearer token; defaults to OPENAI_API_KEY env var if set")
    parser.add_argument("--extra-body", default=None, help='Extra JSON merged into request body, e.g. \'{"chat_template_kwargs":{"enable_thinking":false}}\'')
    parser.add_argument("--insecure", action="store_true", help="Skip TLS certificate verification for self-signed endpoints")
    parser.add_argument("--hardware-note", default="", help="Free-text hardware description recorded in the report, e.g. '2x L40S TP=2'")
    parser.add_argument("--out", "-o", default="kvlens-results.json", help="Output JSON path (default: kvlens-results.json)")
    parser.add_argument("--html", default=None, help="Output HTML report path (defaults to same basename as --out)")
    parser.add_argument("--no-html", action="store_true", help="Do not write the HTML report")
    parser.add_argument("--md", default=None, help="Optional Markdown report output path")
    parser.add_argument("--version", action="version", version=f"kvlens {__version__}")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.requests < 1 or args.input_tokens < 16 or args.output_tokens < 1:
        parser.error("--requests >= 1, --input-tokens >= 16 and --output-tokens >= 1 are required")
    if args.shared_prefix_tokens < 0 or args.shared_prefix_tokens > args.input_tokens:
        parser.error("--shared-prefix-tokens must be between 0 and --input-tokens")
    if args.qps is not None and args.concurrency is not None:
        parser.error("--qps and --concurrency are mutually exclusive")
    if args.qps is None and args.concurrency is None:
        args.concurrency = parse_concurrency_list("1,4,8,16,32,64")

    extra_body = None
    if args.extra_body:
        try:
            extra_body = json.loads(args.extra_body)
        except json.JSONDecodeError as exc:
            parser.error(f"--extra-body is not valid JSON: {exc}")
        if not isinstance(extra_body, dict):
            parser.error("--extra-body must decode to a JSON object")

    full_url = resolve_chat_completions_url(args.url)
    public_url = redact_url(args.url)

    print(f"KVLens benchmark v{__version__} -> {full_url}")

    levels = []
    offset = 0
    if args.qps is not None:
        print(f"Model: {args.model} | mode: open-loop | qps levels: {args.qps} | requests/level: {args.requests}")
        for i, q in enumerate(args.qps):
            print(f"[{i + 1}/{len(args.qps)}] open-loop qps={q:g} (target {q:g} req/s) ...", flush=True)
            level = run_open_loop_level(
                url=full_url,
                model=args.model,
                qps=q,
                requests_per_level=args.requests,
                input_tokens=args.input_tokens,
                output_tokens=args.output_tokens,
                shared_prefix_tokens=args.shared_prefix_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
                warmup_requests=args.warmup,
                api_key=args.api_key,
                extra_body=extra_body,
                insecure=args.insecure,
                counter_offset=offset,
                seed=20260101 + i,
            )
            offset += args.requests
            levels.append(level)
            print(
                f"    offeredQps={level['offeredQps']:g}  RPS={level['rps']:.2f}  "
                f"peak in-flight={level['concurrency']}  output={level['outputTokensPerSec']:.1f} tok/s  "
                f"TTFT first/answer p50={level['ttftFirstMs']['p50']:.0f}/{level['ttftMs']['p50']:.0f} ms  "
                f"TPOT p50/p95={level['tpotMs']['p50']:.1f}/{level['tpotMs']['p95']:.1f} ms  "
                f"errors={level['errors']}/{level['requests']}",
                flush=True,
            )
            for err in level.get("topErrors", []):
                print(f"    error ({err['count']}x): {err['message']}", flush=True)
        config = {
            "mode": "open-loop",
            "concurrencyLevels": [],
            "qpsLevels": args.qps,
            "requestsPerLevel": args.requests,
            "inputTokens": args.input_tokens,
            "outputTokens": args.output_tokens,
            "sharedPrefixTokens": args.shared_prefix_tokens,
            "temperature": args.temperature,
        }
    else:
        print(f"Model: {args.model} | mode: closed-loop | levels: {args.concurrency} | requests/level: {args.requests}")
        for i, c in enumerate(args.concurrency):
            print(f"[{i + 1}/{len(args.concurrency)}] concurrency={c} ...", flush=True)
            level = run_concurrency_level(
                url=full_url,
                model=args.model,
                concurrency=c,
                requests_per_level=args.requests,
                input_tokens=args.input_tokens,
                output_tokens=args.output_tokens,
                shared_prefix_tokens=args.shared_prefix_tokens,
                temperature=args.temperature,
                timeout=args.timeout,
                warmup_requests=args.warmup,
                api_key=args.api_key,
                extra_body=extra_body,
                insecure=args.insecure,
                counter_offset=offset,
            )
            offset += args.requests
            levels.append(level)
            print(
                f"    RPS={level['rps']:.2f}  output={level['outputTokensPerSec']:.1f} tok/s  "
                f"TTFT first/answer p50={level['ttftFirstMs']['p50']:.0f}/{level['ttftMs']['p50']:.0f} ms  "
                f"TPOT p50/p95={level['tpotMs']['p50']:.1f}/{level['tpotMs']['p95']:.1f} ms  "
                f"errors={level['errors']}/{level['requests']}",
                flush=True,
            )
            for err in level.get("topErrors", []):
                print(f"    error ({err['count']}x): {err['message']}", flush=True)
        config = {
            "mode": "closed-loop",
            "concurrencyLevels": args.concurrency,
            "requestsPerLevel": args.requests,
            "inputTokens": args.input_tokens,
            "outputTokens": args.output_tokens,
            "sharedPrefixTokens": args.shared_prefix_tokens,
            "temperature": args.temperature,
        }

    report = build_report(
        endpoint=public_url,
        model=args.model,
        levels=levels,
        hardware_note=args.hardware_note,
        config=config,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    written = [str(out_path)]

    if not args.no_html:
        html_path = Path(args.html) if args.html else out_path.with_suffix(".html")
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html_path.write_text(render_html_report(report), encoding="utf-8")
        written.append(str(html_path))

    if args.md:
        md_path = Path(args.md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown_report(report), encoding="utf-8")
        written.append(str(md_path))

    print("Saved: " + ", ".join(written))
    total_requests = sum(lv["requests"] for lv in levels)
    total_errors = sum(lv["errors"] for lv in levels)
    if total_requests > 0 and total_errors == total_requests:
        print("All measured requests failed. Check --url, --model, auth, and context length.", file=sys.stderr)
        return 2
    print("Import the JSON report in KVLens -> Calibrate to fit hardware efficiency parameters.")
    return 0
