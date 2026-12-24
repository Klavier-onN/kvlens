import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kvlens.cli import main as cli_main, parse_concurrency_list  # noqa: E402
from kvlens.report import build_report, render_html_report, render_markdown_report  # noqa: E402
from kvlens.runner import (  # noqa: E402
    build_messages,
    redact_url,
    resolve_chat_completions_url,
    run_concurrency_level,
)


class MockHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        return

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

            for i in range(max_tokens):
                piece = f"tok{i} "
                chunk = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                if i < max_tokens - 1:
                    time.sleep(0.004)

            # Final usage-only chunk with empty choices (real OpenAI/vLLM behavior).
            usage_chunk = {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [],
                "usage": {"prompt_tokens": 512, "completion_tokens": max_tokens},
            }
            self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except BrokenPipeError:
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
        self.assertEqual(level["errors"], 0)
        self.assertEqual(level["requests"], 8)
        self.assertEqual(level["completionTokensTotal"], 8 * 12)
        self.assertEqual(level["avgPromptTokensMeasured"], 512.0)
        # Keepalive arrives at ~25ms, real token at ~55ms -> TTFT must be >= 45ms.
        self.assertGreaterEqual(level["ttftMs"]["p50"], 45.0)
        self.assertGreater(level["tpotMs"]["p50"], 1.0)
        self.assertEqual(level["tokenCountUsageRatio"], 1.0)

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
                "concurrencyLevels": [2],
                "requestsPerLevel": 2,
                "inputTokens": 64,
                "outputTokens": 4,
                "temperature": 0,
            },
        )
        html_doc = render_html_report(report)
        self.assertIn("&lt;script&gt;", html_doc)
        self.assertNotIn("<script>alert(1)</script>", html_doc)
        md = render_markdown_report(report)
        self.assertIn("| 2 |", md)
        self.assertEqual(report["schema"], "kvlens.benchmark/v1")

    def test_cli_end_to_end_and_exit_codes(self) -> None:
        import tempfile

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
            self.assertEqual(len(data["levels"]), 2)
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

    def test_parse_concurrency_validation(self) -> None:
        self.assertEqual(parse_concurrency_list("8,1,4,8"), [1, 4, 8])


if __name__ == "__main__":
    unittest.main()
