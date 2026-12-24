import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kvlens.stats import percentile, summarize  # noqa: E402


class StatsTests(unittest.TestCase):
    def test_percentile_nearest_rank(self) -> None:
        vals = [float(x) for x in range(1, 101)]
        self.assertEqual(percentile(vals, 0.5), 50.0)
        self.assertEqual(percentile(vals, 0.95), 95.0)
        self.assertEqual(percentile(vals, 1.0), 100.0)

    def test_summarize_keys_and_empty(self) -> None:
        s = summarize([10, 20, 30, 40])
        self.assertEqual(s["mean"], 25.0)
        self.assertEqual(s["min"], 10.0)
        self.assertEqual(s["max"], 40.0)
        empty = summarize([])
        self.assertEqual(empty["p50"], 0.0)


if __name__ == "__main__":
    unittest.main()
