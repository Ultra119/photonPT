"""Small end-to-end checks for the WSL/Linux runner and its saved artifacts."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

RUN = Path(__file__).resolve().parents[2] / "tools/offline/run.sh"


def capture(output, *args, check=True):
    return subprocess.run(
        ["bash", RUN, "clouds", "--only", "tops", "base", "--size", "193", "109",
         "--samples", "2", "--output", output, *args],
        text=True, stdout=subprocess.PIPE, stderr=None if check else subprocess.PIPE, check=check,
    )


class OfflineTest(unittest.TestCase):
    def test_replay(self):
        with TemporaryDirectory() as parent:
            first, second, bad = [Path(parent) / name for name in ("a", "b", "bad")]
            capture(first)
            capture(second, "--compare", first, "--verify")
            report = json.loads((second / "results.json").read_text())
            self.assertEqual(report["checks"]["max_drift"], 0)
            self.assertEqual(set(report["results"]), {"tops", "base"})
            for name, metrics in report["results"].items():
                self.assertEqual(metrics["max_delta"], 0)
                self.assertGreater(metrics["mean_opacity"], 0)
                self.assertLess(metrics["mean_opacity"], 1)
                self.assertTrue((second / "before" / f"{name}.png").is_file())
            page = (second / "index.html").read_text()
            self.assertIn("rgb_sha256", page)
            self.assertNotIn("<!--REPORT-->", page)
            result = capture(bad, "--compare", first, "--camera", "1", "90", "1", "0", "0",
                             check=False)
            self.assertEqual(result.returncode, 2)
            self.assertIn("capture settings differ", result.stderr)
            self.assertFalse(bad.exists())


if __name__ == "__main__":
    unittest.main()
