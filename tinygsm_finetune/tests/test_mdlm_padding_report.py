"""Prevent the padding report from mixing response and total token budgets."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_mdlm_padding import read_evaluation


class PaddingReportTests(unittest.TestCase):
    def test_total512_requires_every_prompt_plus_response_to_fit_exactly(self):
        protocol = json.loads((ROOT / "configs/qwen_coder_gsm8k_total512.json").read_text())
        metrics = dict(complete=True, examples=1319, correct=1, protocol=protocol)
        rows = [dict(row_id=i, correct=i == 0, prompt_tokens=100, output_ids=[3]*412) for i in range(1319)]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "metrics.json").write_text(json.dumps(metrics))
            predictions = out / "predictions.jsonl"
            predictions.write_text("".join(json.dumps(row)+"\n" for row in rows))
            self.assertEqual(read_evaluation(out, total512=True)["correct"], 1)
            with self.assertRaisesRegex(ValueError, "Different evaluation protocol"):
                read_evaluation(out)
            rows[0]["output_ids"].pop()
            predictions.write_text("".join(json.dumps(row)+"\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "Not exactly 512 total"):
                read_evaluation(out, total512=True)


if __name__ == "__main__":
    unittest.main()
