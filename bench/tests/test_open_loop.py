import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from test_runner import MockHandler
except ImportError:  # pragma: no cover - support package-style discovery
    from bench.tests.test_runner import MockHandler

from kvlens.cli import main as cli_main  # noqa: E402
from kvlens.report import build_report, render_html_report, render_markdown_report  # noqa: E402
from kvlens.runner import run_open_loop_level  # noqa: E402


class OpenLoopTests(unittest.TestCase):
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

    def test_cli_open_loop_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "open-loop.json"
            code = cli_main([
                "--url", self.base_url,
                "--model", "mock-model",
                "--qps", "20,60",
                "--requests", "8",
                "--output-tokens", "4",
                "--warmup", "0",
                "--out", str(out),
                "--no-html",
            ])
            self.assertEqual(code, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["schema"], "kvlens.benchmark/v2")
            self.assertEqual(data["config"]["mode"], "open-loop")
            self.assertEqual(data["config"]["qpsLevels"], [20.0, 60.0])
            self.assertEqual(data["config"]["concurrencyLevels"], [])
            self.assertEqual(len(data["levels"]), 2)

            for lv, expected_qps in zip(data["levels"], [20.0, 60.0]):
                self.assertEqual(lv["mode"], "open-loop")
                self.assertEqual(lv["offeredQps"], expected_qps)
                self.assertIsInstance(lv["concurrency"], int)
                self.assertGreaterEqual(lv["concurrency"], 1)
                self.assertGreater(lv["rps"], 0.0)
                self.assertEqual(lv["requests"], 8)
                self.assertEqual(lv["errors"], 0)
                self.assertIn("ttftFirstMs", lv)
                self.assertEqual(lv["ttftFirstMs"]["p50"], lv["ttftMs"]["p50"])

            md = render_markdown_report(data)
            self.assertIn("Offered QPS", md)
            self.assertIn("Peak in-flight", md)
            self.assertIn("TTFT first p50", md)

            html_doc = render_html_report(data)
            self.assertIn("Offered QPS", html_doc)
            self.assertIn("Peak in-flight", html_doc)
            self.assertIn("TTFT first p50", html_doc)
            self.assertIn("TTFT answer p50", html_doc)

    def test_open_loop_peak_in_flight_exceeds_closed_loop_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "slow-open.json"
            code = cli_main([
                "--url", self.base_url,
                "--model", "mock-slow-model",
                "--qps", "40",
                "--requests", "12",
                "--input-tokens", "64",
                "--output-tokens", "4",
                "--warmup", "0",
                "--out", str(out),
                "--no-html",
            ])
            self.assertEqual(code, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            lv = data["levels"][0]
            self.assertEqual(lv["mode"], "open-loop")
            self.assertEqual(lv["offeredQps"], 40.0)
            self.assertEqual(lv["requests"], 12)
            self.assertEqual(lv["errors"], 0)
            # Each mock request sleeps ~120ms+; at 40 req/s arrivals overlap heavily.
            self.assertGreater(lv["concurrency"], 1)

    def test_run_open_loop_level_direct_api_and_html_escaping(self) -> None:
        level = run_open_loop_level(
            url=self.base_url,
            model="mock-<b>open</b>",
            qps=25.0,
            requests_per_level=10,
            input_tokens=64,
            output_tokens=4,
            shared_prefix_tokens=0,
            temperature=0,
            timeout=5,
            warmup_requests=3,
            seed=12345,
        )
        self.assertEqual(level["mode"], "open-loop")
        self.assertEqual(level["offeredQps"], 25.0)
        self.assertGreaterEqual(level["concurrency"], 1)
        self.assertEqual(level["requests"], 10)
        self.assertEqual(level["errors"], 0)
        self.assertGreater(level["rps"], 0.0)
        self.assertIn("ttftFirstMs", level)
        self.assertIn("reasoningTokens", level)
        self.assertIn("answerTokens", level)

        report = build_report(
            endpoint=self.base_url,
            model="mock-<b>open</b>",
            levels=[level],
            config={
                "mode": "open-loop",
                "concurrencyLevels": [],
                "qpsLevels": [25.0],
                "requestsPerLevel": 10,
                "inputTokens": 64,
                "outputTokens": 4,
                "sharedPrefixTokens": 0,
                "temperature": 0,
            },
        )
        html_doc = render_html_report(report)
        self.assertNotIn("<b>open</b>", html_doc)
        self.assertIn("mock-&lt;b&gt;open&lt;/b&gt;", html_doc)
        self.assertIn("open-loop", html_doc)
        md = render_markdown_report(report)
        self.assertIn("open-loop", md)


if __name__ == "__main__":
    unittest.main()
