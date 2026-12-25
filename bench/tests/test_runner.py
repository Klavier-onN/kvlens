import argparse
import contextlib
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kvlens import __version__  # noqa: E402
from kvlens.cli import (  # noqa: E402
    build_parser,
    main as cli_main,
    parse_concurrency_list,
    parse_qps_list,
)
from kvlens.report import build_report, render_html_report, render_markdown_report  # noqa: E402
from kvlens.runner import (  # noqa: E402
    RequestSample,
    build_messages,
    redact_url,
    resolve_chat_completions_url,
    run_concurrency_level,
    stream_chat_completion,
)


class MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def _write_chunk(self, model: str, delta: dict) -> None:
        chunk = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        }
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.flush()

    def _write_usage_and_done(self, model: str, completion_tokens: int) -> None:
        usage_chunk = {
            "id": "chatcmpl-mock",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [],
            "usage": {"prompt_tokens": 512, "completion_tokens": completion_tokens},
        }
        self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")

        if self.headers.get("Authorization") == "Bearer bad-token":
            payload = json.dumps({"error": {"message": "invalid api key"}}).encode()
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        model = body.get("model", "mock-model")
        max_tokens = int(body.get("max_tokens", 8))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        try:
            # SSE keep-alive comment before first real token: must NOT count as TTFT.
            time.sleep(0.025)
            self.wfile.write(b": ping\n\n")
            self.wfile.flush()
            time.sleep(0.03)

            if "empty-stream" in model:
                # Only empty strings, role deltas, and keep-alives: zero generation tokens.
                self.wfile.write(b": ping\n\n")
                self._write_chunk(model, {"role": "assistant", "content": ""})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            if "reasoning-only" in model:
                for i in range(4):
                    self._write_chunk(model, {"reasoning_content": "think", "content": ""})
                    if i < 3:
                        time.sleep(0.004)
                self._write_usage_and_done(model, 4)
                return

            if "reasoning" in model:
                # 5 reasoning chunks (~4.5ms apart, with empty content strings),
                # then 6 answer chunks, total completion_tokens = 11.
                for _ in range(5):
                    self._write_chunk(model, {"reasoning_content": "think", "content": ""})
                    time.sleep(0.0045)
                for i in range(6):
                    self._write_chunk(model, {"content": "ans"})
                    if i < 5:
                        time.sleep(0.004)
                self._write_usage_and_done(model, 11)
                return

            if "slow" in model:
                # Simulate slow generation (~120ms extra per request) for overlap tests.
                time.sleep(0.12)

            # Standard role-only first chunk with empty content string: not a token.
            self._write_chunk(model, {"role": "assistant", "content": ""})

            for i in range(max_tokens):
                self._write_chunk(model, {"content": f"tok{i} "})
                if i < max_tokens - 1:
                    time.sleep(0.004)

            # Final usage-only chunk with empty choices (real OpenAI/vLLM behavior).
            self._write_usage_and_done(model, max_tokens)
        except (BrokenPipeError, ConnectionResetError):
            pass


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{port}/v1"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_version_matches_pyproject(self) -> None:
        pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
        declared = next(line.split("=", 1)[1].strip().strip('"') for line in pyproject.splitlines() if line.startswith("version = "))
        self.assertEqual(__version__, declared)

    def test_url_resolution_and_redaction(self) -> None:
        self.assertEqual(resolve_chat_completions_url("http://x:8000"), "http://x:8000/v1/chat/completions")
        self.assertEqual(resolve_chat_completions_url("http://x:8000/v1/"), "http://x:8000/v1/chat/completions")
        self.assertEqual(
            resolve_chat_completions_url("http://x:8000/v1/chat/completions"),
            "http://x:8000/v1/chat/completions",
        )
        redacted = redact_url("https://user:secret@host/v1?api_key=topsecret")
        self.assertNotIn("secret", redacted)
        self.assertNotIn("topsecret", redacted)

    def test_messages_unique_nonce_prevents_unintended_prefix_sharing(self) -> None:
        a = build_messages(512, 0, 1)[0]["content"]
        b = build_messages(512, 0, 2)[0]["content"]
        self.assertNotEqual(a[:40], b[:40])
        c = build_messages(512, 256, 1)[0]["content"]
        d = build_messages(512, 256, 2)[0]["content"]
        self.assertEqual(c[:200], d[:200])

    def test_request_sample_new_fields_have_defaults(self) -> None:
        s = RequestSample(ok=True, ttft_ms=12.0)
        self.assertTrue(s.ok)
        self.assertEqual(s.ttft_first_ms, 0.0)
        self.assertEqual(s.reasoning_tokens, 0)
        self.assertEqual(s.answer_tokens, 0)
        self.assertIsNone(s.error)

    def test_streaming_metrics_and_usage_tokens(self) -> None:
        level = run_concurrency_level(
            url=self.base_url,
            model="mock-model",
            concurrency=4,
            requests_per_level=8,
            input_tokens=512,
            output_tokens=12,
            shared_prefix_tokens=0,
            temperature=0,
            timeout=10,
            warmup_requests=2,
        )
        self.assertEqual(level["mode"], "closed-loop")
        self.assertEqual(level["concurrency"], 4)
        self.assertNotIn("offeredQps", level)
        self.assertEqual(level["errors"], 0)
        self.assertEqual(level["requests"], 8)
        self.assertEqual(level["completionTokensTotal"], 8 * 12)
        self.assertEqual(level["reasoningTokensTotal"], 0)
        self.assertEqual(level["avgPromptTokensMeasured"], 512.0)
        # Keepalive arrives at ~25ms, real token at ~55ms -> TTFT must be >= 45ms.
        self.assertGreaterEqual(level["ttftFirstMs"]["p50"], 45.0)
        self.assertEqual(level["ttftFirstMs"]["p50"], level["ttftMs"]["p50"])
        self.assertEqual(level["reasoningTokens"]["mean"], 0.0)
        self.assertEqual(level["answerTokens"]["mean"], 12.0)
        self.assertGreater(level["tpotMs"]["p50"], 1.0)
        self.assertEqual(level["tokenCountUsageRatio"], 1.0)

    def test_reasoning_ttft_separation_and_token_counts(self) -> None:
        level = run_concurrency_level(
            url=self.base_url,
            model="mock-reasoning-model",
            concurrency=2,
            requests_per_level=6,
            input_tokens=128,
            output_tokens=16,
            shared_prefix_tokens=0,
            temperature=0,
            timeout=10,
            warmup_requests=1,
        )
        self.assertEqual(level["errors"], 0)
        self.assertEqual(level["mode"], "closed-loop")
        self.assertGreaterEqual(level["ttftFirstMs"]["p50"], 45.0)
        self.assertGreaterEqual(level["ttftMs"]["p50"] - level["ttftFirstMs"]["p50"], 12.0)
        self.assertEqual(level["reasoningTokensTotal"], 6 * 5)
        self.assertEqual(level["completionTokensTotal"], 6 * 11)
        self.assertAlmostEqual(level["reasoningTokens"]["mean"], 5.0, delta=0.1)
        self.assertAlmostEqual(level["answerTokens"]["mean"], 6.0, delta=0.1)
        self.assertEqual(level["answerTokens"]["p50"], 6.0)
        self.assertEqual(level["reasoningTokens"]["p50"], 5.0)

        sample = stream_chat_completion(
            url=self.base_url,
            model="mock-reasoning-model",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
            temperature=0,
            timeout=10,
        )
        self.assertTrue(sample.ok)
        self.assertEqual(sample.reasoning_tokens, 5)
        self.assertEqual(sample.answer_tokens, 6)
        self.assertEqual(sample.completion_tokens, 11)
        self.assertEqual(len(sample.itls_ms), 10)
        self.assertGreaterEqual(sample.ttft_first_ms, 45.0)
        self.assertGreaterEqual(sample.ttft_ms - sample.ttft_first_ms, 12.0)

    def test_reasoning_only_stream_falls_back_ttft_ms_to_ttft_first(self) -> None:
        sample = stream_chat_completion(
            url=self.base_url,
            model="mock-reasoning-only",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=16,
            temperature=0,
            timeout=10,
        )
        self.assertTrue(sample.ok)
        self.assertEqual(sample.reasoning_tokens, 4)
        self.assertEqual(sample.answer_tokens, 0)
        self.assertEqual(sample.completion_tokens, 4)
        self.assertEqual(sample.ttft_ms, sample.ttft_first_ms)

        level = run_concurrency_level(
            url=self.base_url,
            model="mock-reasoning-only",
            concurrency=1,
            requests_per_level=2,
            input_tokens=64,
            output_tokens=8,
            shared_prefix_tokens=0,
            temperature=0,
            timeout=10,
            warmup_requests=0,
        )
        self.assertEqual(level["ttftFirstMs"]["p50"], level["ttftMs"]["p50"])
        self.assertEqual(level["answerTokens"]["mean"], 0.0)

    def test_stream_without_any_generation_tokens_fails(self) -> None:
        sample = stream_chat_completion(
            url=self.base_url,
            model="mock-empty-stream",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=8,
            temperature=0,
            timeout=10,
        )
        self.assertFalse(sample.ok)
        self.assertEqual(sample.error, "Stream ended without any content chunks")

    def test_error_handling_records_errors_not_exceptions(self) -> None:
        level = run_concurrency_level(
            url=self.base_url,
            model="mock-model",
            concurrency=2,
            requests_per_level=4,
            input_tokens=128,
            output_tokens=8,
            shared_prefix_tokens=0,
            temperature=0,
            timeout=5,
            warmup_requests=0,
            api_key="bad-token",
        )
        self.assertEqual(level["errors"], 4)
        self.assertTrue(level["topErrors"])
        self.assertIn("401", level["topErrors"][0]["message"])

    def test_report_files_and_html_escaping(self) -> None:
        level = run_concurrency_level(
            url=self.base_url,
            model='mock-<script>alert(1)</script>',
            concurrency=2,
            requests_per_level=2,
            input_tokens=64,
            output_tokens=4,
            shared_prefix_tokens=0,
            temperature=0,
            timeout=5,
            warmup_requests=0,
        )
        report = build_report(
            endpoint=self.base_url,
            model='mock-<script>alert(1)</script>',
            levels=[level],
            config={
                "mode": "closed-loop",
                "concurrencyLevels": [2],
                "requestsPerLevel": 2,
                "inputTokens": 64,
                "outputTokens": 4,
                "temperature": 0,
            },
        )
        self.assertEqual(report["schema"], "kvlens.benchmark/v2")
        self.assertIn("ttftFirstMs", report["metadata"]["methodology"])
        self.assertIn("Poisson", report["metadata"]["methodology"])
        self.assertEqual(report["metadata"]["kvlensVersion"], __version__)

        html_doc = render_html_report(report)
        self.assertIn("&lt;script&gt;", html_doc)
        self.assertNotIn("<script>alert(1)</script>", html_doc)
        self.assertIn("TTFT first p50", html_doc)
        self.assertIn("TTFT answer p50", html_doc)

        md = render_markdown_report(report)
        self.assertIn("| 2 |", md)
        self.assertIn("TTFT first p50 (ms)", md)
        self.assertIn("TTFT answer p50 (ms)", md)

    def test_cli_end_to_end_and_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results.json"
            html_out = Path(tmp) / "report.html"
            code = cli_main([
                "--url", self.base_url,
                "--model", "mock-model",
                "--concurrency", "1,2",
                "--requests", "4",
                "--output-tokens", "6",
                "--warmup", "1",
                "--out", str(out),
                "--html", str(html_out),
            ])
            self.assertEqual(code, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], "kvlens.benchmark/v2")
            self.assertEqual(data["config"]["mode"], "closed-loop")
            self.assertEqual(data["config"]["concurrencyLevels"], [1, 2])
            self.assertEqual(len(data["levels"]), 2)
            for lv in data["levels"]:
                self.assertEqual(lv["mode"], "closed-loop")
                self.assertEqual(lv["ttftFirstMs"]["p50"], lv["ttftMs"]["p50"])
            self.assertTrue(html_out.exists())

            bad_code = cli_main([
                "--url", self.base_url,
                "--model", "mock-model",
                "--concurrency", "1",
                "--requests", "2",
                "--warmup", "0",
                "--api-key", "bad-token",
                "--out", str(Path(tmp) / "bad.json"),
                "--no-html",
            ])
            self.assertEqual(bad_code, 2)

    def test_default_concurrency_and_qps_override_default(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["--model", "m"])
        self.assertIsNone(args.concurrency)
        self.assertIsNone(args.qps)

        fake_level = run_concurrency_level(
            url=self.base_url,
            model="mock-model",
            concurrency=1,
            requests_per_level=1,
            input_tokens=64,
            output_tokens=2,
            shared_prefix_tokens=0,
            temperature=0,
            timeout=5,
            warmup_requests=0,
        )

        fake_open_level = dict(fake_level)
        fake_open_level.update({"mode": "open-loop", "offeredQps": 5.0, "concurrency": 2})

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "default.json"
            with mock.patch("kvlens.cli.run_concurrency_level", return_value=dict(fake_level)) as m_closed:
                code = cli_main(["--url", self.base_url, "--model", "mock-model", "--out", str(out), "--no-html"])
            self.assertEqual(code, 0)
            called_concs = [call.kwargs["concurrency"] for call in m_closed.call_args_list]
            self.assertEqual(called_concs, [1, 4, 8, 16, 32, 64])
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["config"]["mode"], "closed-loop")
            self.assertEqual(data["config"]["concurrencyLevels"], [1, 4, 8, 16, 32, 64])

            out_qps = Path(tmp) / "qps.json"
            with mock.patch("kvlens.cli.run_concurrency_level") as m_closed_qps:
                with mock.patch("kvlens.cli.run_open_loop_level", return_value=fake_open_level) as m_open:
                    code = cli_main([
                        "--url", self.base_url, "--model", "mock-model",
                        "--qps", "5,2.5", "--out", str(out_qps), "--no-html",
                    ])
            self.assertEqual(code, 0)
            m_closed_qps.assert_not_called()
            self.assertEqual([call.kwargs["qps"] for call in m_open.call_args_list], [2.5, 5.0])
            data_qps = json.loads(out_qps.read_text(encoding="utf-8"))
            self.assertEqual(data_qps["config"]["mode"], "open-loop")
            self.assertEqual(data_qps["config"]["concurrencyLevels"], [])
            self.assertEqual(data_qps["config"]["qpsLevels"], [2.5, 5.0])

    def test_parse_concurrency_validation(self) -> None:
        self.assertEqual(parse_concurrency_list("8,1,4,8"), [1, 4, 8])
        for bad in ("0", "-1", "abc", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_concurrency_list(bad)

    def test_parse_qps_validation(self) -> None:
        self.assertEqual(parse_qps_list("10,2.5,2.5"), [2.5, 10.0])
        self.assertEqual(parse_qps_list(" 5 , 2.5 "), [2.5, 5.0])
        for bad in ("0", "-1", "abc", "", "   ", ",", "nan", "inf"):
            with self.assertRaises(argparse.ArgumentTypeError, msg=f"expected failure for {bad!r}"):
                parse_qps_list(bad)

    def test_cli_qps_and_concurrency_mutually_exclusive(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                cli_main(["--model", "m", "--qps", "2", "--concurrency", "4"])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
