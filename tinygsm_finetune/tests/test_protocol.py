"""Checks for scientific evaluation errors: alignment, padding, ordering and scoring."""
import json
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "vendor"))
from decoder import choose_reveals, generate, pack_prompts, trim_completion
from score_batch import score_one
from puma_scoring import evaluate_samples
import qwen_reference_sampling


class ToyModel:
    def __init__(self):
        self.inputs = []

    def __call__(self, input_ids, attention_mask, position_ids, use_cache, logits_to_keep):
        assert not use_cache
        self.inputs.append(input_ids.clone())
        shape = (*input_ids[:, -logits_to_keep:].shape, 20)
        logits = torch.zeros(shape)
        # More confident at the right, so a full-sequence sampler should start there.
        for j in range(logits_to_keep):
            logits[:, j, 3 + j] = 3. + j
        return SimpleNamespace(logits=logits)


class ReferenceToyModel:
    """Context-dependent logits; confidence increases toward future blocks."""
    device = torch.device("cpu")

    def __init__(self):
        self.inputs = []

    def __call__(self, input_ids, attention_mask=None, position_ids=None,
                 use_cache=False, logits_to_keep=None):
        self.inputs.append(input_ids.clone())
        batch, length = input_ids.shape
        logits = torch.zeros(batch, length, 32)
        logits[..., 31] = -100
        offset = (input_ids.masked_fill(input_ids == 31, 0).sum(dim=1) % 8).tolist()
        for i in range(batch):
            for j in range(length):
                logits[i, j, 2 + (j + offset[i]) % 20] = 2. + j / 5.
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:]
        return SimpleNamespace(logits=logits)


class ProtocolTests(unittest.TestCase):
    def test_fixed_total_matches_individual_decoding_without_prompt_changes(self):
        prompts = [[4, 5], [7, 8, 9, 10]]
        candidate = ReferenceToyModel()
        actual, steps = generate(candidate, prompts, generation_length=None, total_length=8,
                                 unmasking_num=1, pad_id=0, mask_id=31, device="cpu")
        self.assertEqual([len(row) for row in actual], [6, 4])
        self.assertEqual(steps, 6)
        for i, prompt in enumerate(prompts):
            expected, _ = generate(ReferenceToyModel(), [prompt], generation_length=8-len(prompt),
                                   unmasking_num=1, pad_id=0, mask_id=31, device="cpu")
            self.assertEqual(actual[i], expected[0])
            for seen in candidate.inputs:
                self.assertEqual(list(seen.shape), [2, 8])
                self.assertEqual(seen[i, :len(prompt)].tolist(), prompt)
        with self.assertRaisesRegex(ValueError, "response position"):
            generate(ReferenceToyModel(), [[1] * 8], generation_length=None, total_length=8,
                     unmasking_num=1, pad_id=0, mask_id=31, device="cpu")

    def test_fixed_total_protocol_is_unambiguous(self):
        from evaluate import load_protocol
        fixed = ROOT / "configs/qwen_coder_gsm8k_total512.json"
        cfg = load_protocol(fixed)
        self.assertEqual(cfg["max_total_tokens"], 512)
        self.assertIsNone(cfg["max_new_tokens"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            for change in ({"max_new_tokens": 512}, {"max_total_tokens": 0},
                           {"diffusion_layout": "block", "block_size": 64}, {"unmasking_num": 2}):
                path.write_text(json.dumps(dict(cfg, **change)))
                with self.assertRaises(ValueError):
                    load_protocol(path)

    def test_padding_and_positions(self):
        ids, mask, positions = pack_prompts([[3, 4], [5, 6, 7]], 2, 0, 19, "cpu")
        self.assertEqual(ids.tolist(), [[0, 3, 4, 19, 19], [5, 6, 7, 19, 19]])
        self.assertEqual(mask.tolist(), [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1]])
        self.assertEqual(positions.tolist(), [[0, 0, 1, 2, 3], [0, 1, 2, 3, 4]])

    def test_confidence_is_normalized_probability_not_largest_logit(self):
        # First position has larger logits but is uncertain between two tokens.
        logits = torch.tensor([[[100., 100., -100.], [5., 0., -100.]]])
        predictions, chosen = choose_reveals(logits, torch.ones(1, 2, dtype=torch.bool), 2, 1)
        self.assertEqual(chosen.tolist(), [[False, True]])
        self.assertEqual(predictions.tolist(), [[0, 0]])

    def test_mask_cannot_be_committed_and_visible_tokens_are_excluded(self):
        logits = torch.tensor([[[0., 5., 100.], [8., 0., 100.]]])
        predictions, chosen = choose_reveals(logits, torch.tensor([[True, False]]), 2, 2)
        self.assertEqual(predictions.tolist(), [[1, 0]])
        self.assertEqual(chosen.tolist(), [[True, False]])

    def test_full_sequence_order_and_final_partial_quota(self):
        for count in [1, 2, 3]:
            model = ToyModel()
            outputs, steps = generate(model, [[11, 12], [10, 11, 12]], generation_length=4,
                                      unmasking_num=count, pad_id=0, mask_id=19, device="cpu")
            self.assertEqual(outputs, [[3, 4, 5, 6], [3, 4, 5, 6]])
            self.assertEqual(steps, (4 + count - 1) // count)
            self.assertEqual(model.inputs[1][0, -1].item(), 6)
            for state in model.inputs:
                self.assertEqual(state[:, :3].tolist(), [[0, 11, 12], [10, 11, 12]])

    def test_first_eos_and_no_eos(self):
        self.assertEqual(trim_completion([3, 2, 4, 2], {0, 2}), ([3], True))
        self.assertEqual(trim_completion([3, 4], {0, 2}), ([3, 4], False))

    def test_block_sampler_matches_author_reference(self):
        qwen_reference_sampling.tokenizer = SimpleNamespace(mask_token_id=31)
        for block_size in [2, 4, 8]:
            reference, candidate = ReferenceToyModel(), ReferenceToyModel()
            prompts = [[4, 5], [7, 8]]
            expected = qwen_reference_sampling.generate(
                reference, torch.tensor(prompts), torch.tensor([2, 2]), pad_id=0,
                steps=8, max_new_tokens=8, block_size=block_size, temperature=0.0,
                cfg_scale=0.0, remasking="low_confidence")
            actual, steps = generate(candidate, prompts, generation_length=8, unmasking_num=1,
                                     pad_id=0, mask_id=31, device="cpu", block_size=block_size)
            self.assertEqual(actual, expected[:, 2:].tolist())
            self.assertEqual(steps, 8)
            for left, right in zip(reference.inputs, candidate.inputs):
                torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_future_blocks_stay_masked_and_completed_blocks_stay_fixed(self):
        model = ToyModel()
        generate(model, [[11, 12]], generation_length=4, unmasking_num=1,
                 pad_id=0, mask_id=19, device="cpu", block_size=2)
        self.assertEqual(model.inputs[1][0, -4:].tolist(), [19, 4, 19, 19])
        self.assertEqual(model.inputs[2][0, -4:].tolist(), [3, 4, 19, 19])
        self.assertEqual(model.inputs[3][0, -4:].tolist(), [3, 4, 19, 6])

    def test_full_sequence_matches_frozen_completed_baseline(self):
        path = ROOT / "runs/qwen_coder_baseline_248641/source/decoder.py"
        spec = importlib.util.spec_from_file_location("baseline_decoder", path)
        previous = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(previous)
        for count in [1, 2, 3]:
            kwargs = dict(generation_length=8, unmasking_num=count, pad_id=0, mask_id=31, device="cpu")
            reference, candidate = ReferenceToyModel(), ReferenceToyModel()
            old_output, old_steps = previous.generate(reference, [[4, 5], [7, 8]], **kwargs)
            new_output, new_steps = generate(candidate, [[4, 5], [7, 8]], **kwargs)
            self.assertEqual((new_output, new_steps), (old_output, old_steps))
            for left, right in zip(reference.inputs, candidate.inputs):
                torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_block_size_validation(self):
        for block in [0, -1, 3]:
            with self.assertRaises(ValueError):
                generate(ToyModel(), [[11]], generation_length=4, unmasking_num=1,
                         pad_id=0, mask_id=19, device="cpu", block_size=block)

    def test_sweep_rejects_changes_to_prompt_and_scorer_settings(self):
        from evaluate import load_protocol
        base = json.loads((ROOT / "configs/qwen_coder_gsm8k.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            cfg = dict(base, diffusion_layout="block", block_size=64, max_new_tokens=512)
            path.write_text(json.dumps(cfg))
            self.assertEqual(load_protocol(path), cfg)
            for key, value in [("system_prompt", "changed"), ("batch_size", 16),
                               ("scoring_timeout_seconds", 5), ("model_revision", "changed")]:
                path.write_text(json.dumps(dict(cfg, **{key: value})))
                with self.assertRaises(ValueError):
                    load_protocol(path)

    def test_scorer_matches_existing_correctness(self):
        examples = [
            ("```python\ndef simple_math_problem():\n    return 40 + 2\n```", "42", True),
            ("def simple_math_problem():\n    return 43", "42", False),
            ("The answer is 42", "42", False),
            ("def simple_math_problem():\n    return None", "42", False),
            ("def simple_math_problem():\n    return 42.0005", "42", True),
            ("def simple_math_problem():\n    return float('nan')", "42", False),
        ]
        for text, answer, expected in examples:
            score = score_one({"row_id": 0, "completion": text, "answer": answer}, .1)
            self.assertEqual(score["correct"], expected)
            self.assertEqual(score["correct"], evaluate_samples(text, answer, .1))

    def test_timeout_covers_function_body(self):
        score = score_one({"row_id": 0, "completion": "def simple_math_problem():\n    while True: pass",
                           "answer": "42"}, .05)
        self.assertFalse(score["correct"])
        self.assertEqual(score["status"], "_Timeout")

    def test_scorer_process(self):
        from evaluate import execute_batch
        result = execute_batch([{"row_id": 7, "completion": "def simple_math_problem():\n    return 42",
                                 "answer": "42"}], .1)
        self.assertEqual(result[0]["row_id"], 7)
        self.assertTrue(result[0]["correct"])

    def test_large_integer_does_not_abort_scoring_batch(self):
        from evaluate import execute_batch
        rows = [
            {"row_id": 0, "completion": "def simple_math_problem():\n    return 2**20000", "answer": "42"},
            {"row_id": 1, "completion": "def simple_math_problem():\n    return 42", "answer": "42"},
        ]
        result = execute_batch(rows, .1)
        self.assertEqual([r["correct"] for r in result], [False, True])
        self.assertEqual(result[0]["status"], "wrong_number")
        self.assertEqual(result[0]["predicted_number"],
                         {"type": "large_integer", "sign": 1, "bit_length": 20001})
        self.assertFalse(evaluate_samples(rows[0]["completion"], "42", .1))

    def test_scorer_failure_keeps_stderr_and_payload(self):
        from evaluate import execute_batch
        rows = [{"row_id": 0, "completion": "def simple_math_problem(): return 42", "answer": "42"}]
        failure = SimpleNamespace(stdout="", stderr="diagnostic from scorer", returncode=1)
        with tempfile.TemporaryDirectory() as directory, patch("evaluate.subprocess.run", return_value=failure):
            with self.assertRaisesRegex(RuntimeError, "diagnostic from scorer"):
                execute_batch(rows, .1, directory)
            saved = json.loads((Path(directory) / "scoring_failure.json").read_text())
            self.assertEqual(saved["rows"], rows)
            self.assertEqual(saved["stderr"], failure.stderr)


if __name__ == "__main__":
    unittest.main()
