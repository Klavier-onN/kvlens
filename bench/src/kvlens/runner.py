from __future__ import annotations

import http.client
import json
import os
import random
import ssl
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from . import __version__
from .stats import summarize

WORDS = (
    "system memory cache batch token kernel tensor attention layer stream request "
    "latency throughput bandwidth compute cluster vector matrix network buffer shard "
    "replica worker queue schedule prefill decode block page index table record field "
    "client server socket packet timing metric value model weight hidden state sequence"
).split()


@dataclass
class RequestSample:
    ok: bool
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    e2e_ms: float = 0.0
    itls_ms: List[float] = field(default_factory=list)
    completion_tokens: int = 0
    prompt_tokens: Optional[int] = None
    used_usage_tokens: bool = False
    error: Optional[str] = None
    ttft_first_ms: float = 0.0
    reasoning_tokens: int = 0
    answer_tokens: int = 0


def resolve_chat_completions_url(base_url: str) -> str:
    raw = base_url.strip().rstrip("/")
    if raw.endswith("/chat/completions"):
        return raw
    if raw.endswith("/v1"):
        return raw + "/chat/completions"
    return raw + "/v1/chat/completions"


def redact_url(base_url: str) -> str:
    parts = urlsplit(base_url)
    netloc = parts.netloc
    if "@" in netloc:
        netloc = "***@" + netloc.split("@", 1)[1]
    return parts._replace(netloc=netloc, query="", fragment="").geturl()


def build_messages(input_tokens: int, shared_prefix_tokens: int, unique_key: int) -> List[Dict[str, str]]:
    """
    Build deterministic-ish prompts without shipping a tokenizer.
    Exact prompt token counts are read back from server `usage.prompt_tokens` when available.
    """
    prefix_count = max(0, min(shared_prefix_tokens, input_tokens))
    # One English word averages ~1.3 tokens; bias slightly below target to avoid context overflow.
    prefix_words = max(0, int(prefix_count * 0.72))
    body_words = max(8, int((input_tokens - prefix_count) * 0.72))
    rng = random.Random(20260101)

    prefix_text = " ".join(rng.choice(WORDS) for _ in range(prefix_words))
    nonce = f"Request {unique_key} ({random.getrandbits(32):08x}):"
    body_rng = random.Random(unique_key * 7919 + 17)
    body_text = " ".join(body_rng.choice(WORDS) for _ in range(body_words))
    content = (prefix_text + " " + nonce + " " + body_text + " Summarize briefly.").strip()
    return [{"role": "user", "content": content}]


def stream_chat_completion(
    url: str,
    model: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    timeout: float,
    api_key: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    insecure: bool = False,
) -> RequestSample:
    parts = urlsplit(url)
    host = parts.hostname or "127.0.0.1"
    port = parts.port or (443 if parts.scheme == "https" else 80)
    path = parts.path or "/v1/chat/completions"
    if parts.query:
        path += "?" + parts.query

    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        payload.update(extra_body)

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
        "User-Agent": f"kvlens-bench/{__version__}",
    }
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if key:
        headers["Authorization"] = f"Bearer {key}"

    conn: Optional[http.client.HTTPConnection] = None
    t0 = time.perf_counter()
    try:
        if parts.scheme == "https":
            context = ssl._create_unverified_context() if insecure else ssl.create_default_context()
            conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=context)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)

        body = json.dumps(payload)
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status >= 400:
            detail = resp.read(2048).decode("utf-8", errors="replace")
            return RequestSample(ok=False, error=f"HTTP {resp.status}: {detail[:240]}")

        first_gen_t: Optional[float] = None
        first_answer_t: Optional[float] = None
        last_gen_t: Optional[float] = None
        itls: List[float] = []
        reasoning_chunks = 0
        content_chunks = 0
        usage_completion: Optional[int] = None
        usage_prompt: Optional[int] = None

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            # Ignore SSE comments/keep-alives (e.g. ': ping') and event metadata lines.
            if not line or line.startswith(":") or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = data.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("completion_tokens"), int):
                    usage_completion = usage["completion_tokens"]
                if isinstance(usage.get("prompt_tokens"), int):
                    usage_prompt = usage["prompt_tokens"]

            choices = data.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            if not isinstance(delta, dict):
                continue
            content_piece = delta.get("content")
            rc_piece = delta.get("reasoning_content")
            r_piece = delta.get("reasoning")
            has_content = isinstance(content_piece, str) and len(content_piece) > 0
            has_reasoning = (
                isinstance(rc_piece, str) and len(rc_piece) > 0
            ) or (
                isinstance(r_piece, str) and len(r_piece) > 0
            )
            if not has_content and not has_reasoning:
                continue

            now = time.perf_counter()
            if first_gen_t is None:
                first_gen_t = now
            else:
                assert last_gen_t is not None
                itls.append((now - last_gen_t) * 1000.0)
            last_gen_t = now
            if has_content and first_answer_t is None:
                first_answer_t = now
            if has_reasoning:
                reasoning_chunks += 1
            if has_content:
                content_chunks += 1

        end_t = time.perf_counter()
        if first_gen_t is None:
            return RequestSample(
                ok=False,
                e2e_ms=(end_t - t0) * 1000.0,
                error="Stream ended without any content chunks",
            )

        used_usage = usage_completion is not None and usage_completion > 0
        completion_tokens = int(usage_completion) if used_usage else (reasoning_chunks + content_chunks)
        decode_span_ms = ((last_gen_t if last_gen_t is not None else end_t) - first_gen_t) * 1000.0
        tpot_ms = decode_span_ms / max(1, completion_tokens - 1) if completion_tokens > 1 else 0.0
        ttft_first_ms = (first_gen_t - t0) * 1000.0
        ttft_ms = (first_answer_t - t0) * 1000.0 if first_answer_t is not None else ttft_first_ms

        return RequestSample(
            ok=True,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            e2e_ms=(end_t - t0) * 1000.0,
            itls_ms=itls,
            completion_tokens=completion_tokens,
            prompt_tokens=usage_prompt,
            used_usage_tokens=used_usage,
            ttft_first_ms=ttft_first_ms,
            reasoning_tokens=reasoning_chunks,
            answer_tokens=content_chunks,
        )
    except Exception as exc:  # Network and timeout errors become data, never crash a sweep.
        return RequestSample(
            ok=False,
            e2e_ms=(time.perf_counter() - t0) * 1000.0,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def run_concurrency_level(
    url: str,
    model: str,
    concurrency: int,
    requests_per_level: int,
    input_tokens: int,
    output_tokens: int,
    shared_prefix_tokens: int,
    temperature: float,
    timeout: float,
    warmup_requests: int = 4,
    api_key: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    insecure: bool = False,
    counter_offset: int = 0,
) -> Dict[str, Any]:
    def invoke(idx: int) -> RequestSample:
        msgs = build_messages(input_tokens, shared_prefix_tokens, counter_offset + idx)
        return stream_chat_completion(
            url=url,
            model=model,
            messages=msgs,
            max_tokens=output_tokens,
            temperature=temperature,
            timeout=timeout,
            api_key=api_key,
            extra_body=extra_body,
            insecure=insecure,
        )

    # Warm up kernels, CUDA graphs, and connection paths outside measured window.
    warm_count = max(0, min(warmup_requests, concurrency))
    if warm_count > 0:
        with ThreadPoolExecutor(max_workers=warm_count) as pool:
            list(pool.map(invoke, range(1000000, 1000000 + warm_count)))

    start_t = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        samples: List[RequestSample] = list(pool.map(invoke, range(requests_per_level)))
    duration_sec = max(1e-6, time.perf_counter() - start_t)

    return _summarize_level(
        samples=samples,
        duration_sec=duration_sec,
        mode="closed-loop",
        concurrency=concurrency,
    )


def _summarize_level(
    samples: List[RequestSample],
    duration_sec: float,
    mode: str,
    concurrency: int,
    offered_qps: Optional[float] = None,
) -> Dict[str, Any]:
    duration_sec = max(1e-6, duration_sec)
    ok_samples = [s for s in samples if s.ok]
    errors = len(samples) - len(ok_samples)
    error_counter: Counter[str] = Counter(s.error or "unknown" for s in samples if not s.ok)

    ttfts_first = [s.ttft_first_ms for s in ok_samples]
    ttfts = [s.ttft_ms for s in ok_samples]
    tpots = [s.tpot_ms for s in ok_samples if s.completion_tokens > 1]
    itls = [x for s in ok_samples for x in s.itls_ms]
    e2es = [s.e2e_ms for s in ok_samples]

    completion_tokens_total = sum(s.completion_tokens for s in ok_samples)
    reasoning_tokens_total = sum(s.reasoning_tokens for s in ok_samples)
    prompt_token_values = [s.prompt_tokens for s in ok_samples if s.prompt_tokens is not None]
    usage_ratio = sum(1 for s in ok_samples if s.used_usage_tokens) / max(1, len(ok_samples))

    successes = len(ok_samples)
    result: Dict[str, Any] = {
        "mode": mode,
        "concurrency": concurrency,
        "requests": len(samples),
        "errors": errors,
        "completionTokensTotal": completion_tokens_total,
        "reasoningTokensTotal": reasoning_tokens_total,
        "avgPromptTokensMeasured": (
            round(sum(prompt_token_values) / len(prompt_token_values), 1) if prompt_token_values else None
        ),
        "durationSec": round(duration_sec, 3),
        "rps": round(successes / duration_sec, 3),
        "outputTokensPerSec": round(completion_tokens_total / duration_sec, 1),
        "tokenCountUsageRatio": round(usage_ratio, 3),
        "ttftFirstMs": summarize(ttfts_first),
        "ttftMs": summarize(ttfts),
        "reasoningTokens": summarize([s.reasoning_tokens for s in ok_samples]),
        "answerTokens": summarize([s.answer_tokens for s in ok_samples]),
        "tpotMs": summarize(tpots),
        "itlMs": summarize(itls),
        "e2eMs": summarize(e2es),
        "topErrors": [{"message": msg, "count": count} for msg, count in error_counter.most_common(3)],
    }
    if offered_qps is not None:
        result["offeredQps"] = float(offered_qps)
    return result


def run_open_loop_level(
    url: str,
    model: str,
    qps: float,
    requests_per_level: int,
    input_tokens: int,
    output_tokens: int,
    shared_prefix_tokens: int,
    temperature: float,
    timeout: float,
    warmup_requests: int = 4,
    api_key: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    insecure: bool = False,
    counter_offset: int = 0,
    seed: int = 20260101,
) -> Dict[str, Any]:
    if qps <= 0:
        raise ValueError("qps must be > 0")

    def invoke(idx: int) -> RequestSample:
        msgs = build_messages(input_tokens, shared_prefix_tokens, counter_offset + idx)
        return stream_chat_completion(
            url=url,
            model=model,
            messages=msgs,
            max_tokens=output_tokens,
            temperature=temperature,
            timeout=timeout,
            api_key=api_key,
            extra_body=extra_body,
            insecure=insecure,
        )

    # Warm up kernels, CUDA graphs, and connection paths outside measured window.
    warm_count = max(0, min(warmup_requests, max(1, int(qps))))
    if warm_count > 0:
        with ThreadPoolExecutor(max_workers=warm_count) as pool:
            list(pool.map(invoke, range(1000000, 1000000 + warm_count)))

    rng = random.Random(seed)
    offsets: List[float] = []
    cumulative = 0.0
    for _ in range(requests_per_level):
        cumulative += rng.expovariate(qps)
        offsets.append(cumulative)

    samples: List[Optional[RequestSample]] = [None] * requests_per_level
    lock = threading.Lock()
    in_flight = 0
    peak_in_flight = 0
    threads: List[threading.Thread] = []

    def worker(i: int) -> None:
        nonlocal in_flight
        try:
            samples[i] = invoke(i)
        except Exception as exc:
            samples[i] = RequestSample(
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            with lock:
                in_flight -= 1

    start_t = time.perf_counter()
    for i, offset in enumerate(offsets):
        target = start_t + offset
        time.sleep(max(0.0, target - time.perf_counter()))

        t = threading.Thread(target=worker, args=(i,), daemon=False)
        with lock:
            in_flight += 1
            if in_flight > peak_in_flight:
                peak_in_flight = in_flight
        t.start()
        threads.append(t)

    for t in threads:
        t.join()
    duration_sec = max(1e-6, time.perf_counter() - start_t)

    measured_samples: List[RequestSample] = [s for s in samples if s is not None]
    observed_concurrency = max(1, peak_in_flight) if offsets else 1
    return _summarize_level(
        samples=measured_samples,
        duration_sec=duration_sec,
        mode="open-loop",
        concurrency=observed_concurrency,
        offered_qps=qps,
    )
