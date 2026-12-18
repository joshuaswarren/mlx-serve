import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class BenchCsvTest(unittest.TestCase):
    def test_only_replace_output_when_a_report_supplies_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "versions.csv"
            out.write_text("previous measurements\n")
            (root / "model__dev__plain.json").write_text("{}")
            cmd = [sys.executable, str(Path(__file__).with_name("bench_csv.py")),
                   str(root), "--out", str(out)]
            failed = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("no bench block", failed.stderr)
            self.assertEqual(out.read_text(), "previous measurements\n")

            (root / "model__shipped__plain.json").write_text(
                '{"bench":{"decodeTokPerSec":{"median":17}}}')
            mixed = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("no bench block", mixed.stderr)
            self.assertIn("model|shipped|plain|headline||17.0|", out.read_text())


if __name__ == "__main__":
    unittest.main()
