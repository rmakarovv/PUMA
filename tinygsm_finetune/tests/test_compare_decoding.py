"""Ensure a comparison cannot silently include incomplete or mismatched runs."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_decoding import read_run


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.protocol = {"expected_examples": 2, "max_new_tokens": 4,
                         "diffusion_layout": "full", "block_size": None, "system_prompt": "fixed"}
        self.prepared = {"sha256": {"model": "frozen"}, "packages": {"torch": "fixed"}}
        self.rows = [dict(row_id=i, output_ids=[3, 4, 5, 2], denoising_steps=4,
                          correct=i == 0, predicted_number=42, status="correct" if i == 0 else "wrong_number")
                     for i in range(2)]
        self.metrics = {"complete": True, "examples": 2, "correct": 1, "accuracy": .5,
                        "protocol": self.protocol, "numeric_program_rate": 1.,
                        "status_counts": {"correct": 1, "wrong_number": 1},
                        "accuracy_wilson_95": [.0945, .9055], "syntax_valid_rate": 1.,
                        "no_stop_token_rate": 0., "mean_completion_tokens": 3.,
                        "elapsed_seconds": 60., "peak_gpu_allocated_gib": 1.,
                        "runtime": {"slurm_job_id": "fixture"}}
        self.variant = {"name": "fixture", "reuse": str(self.directory), "layout": "full",
                        "budget": 4, "block_size": None}
        self.write()

    def tearDown(self):
        self.temporary.cleanup()

    def write(self):
        for filename, value in [("config.json", self.protocol), ("prepared.json", self.prepared),
                                ("metrics.json", self.metrics)]:
            (self.directory / filename).write_text(json.dumps(value))
        (self.directory / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows))

    def test_valid_run(self):
        summary, rows = read_run(self.variant, self.protocol, self.prepared)
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["accuracy_percent"], 50.)
        self.assertEqual(set(rows), {0, 1})

    def test_duplicate_question_rejected(self):
        self.rows[1]["row_id"] = 0
        self.write()
        with self.assertRaises(ValueError):
            read_run(self.variant, self.protocol, self.prepared)

    def test_incorrect_reported_accuracy_rejected(self):
        self.metrics["correct"] = 2
        self.metrics["accuracy"] = 1.
        self.write()
        with self.assertRaises(ValueError):
            read_run(self.variant, self.protocol, self.prepared)

    def test_changed_prompt_rejected(self):
        original = copy.deepcopy(self.protocol)
        self.protocol["system_prompt"] = "changed"
        self.write()
        with self.assertRaises(ValueError):
            read_run(self.variant, original, self.prepared)

    def test_shortened_generation_rejected(self):
        self.rows[0]["output_ids"] = [3, 2]
        self.write()
        with self.assertRaises(ValueError):
            read_run(self.variant, self.protocol, self.prepared)


if __name__ == "__main__":
    unittest.main()
