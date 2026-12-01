"""Run on a CPU allocation: .train_venv/bin/python -m unittest discover -s tests -v."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoTokenizer, AutoConfig, AutoModelForMaskedLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from mdlm_support import make_messages, verify_reference, validate_training_config
from mdlm_trainer import AuditedCollator, PilotMDLMTrainer, MDLMConfig
from model_loader import register_checkpoint
from evaluate import check_model
from prepare_mdlm_data import recover_pair
from dllm.core.schedulers import LinearAlphaScheduler
from dllm.core.trainers.mdlm import MDLMTrainer
from dllm.utils.data import default_sft_map_fn
from train_mdlm import Monitor, evaluate_generation


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.logits = torch.nn.Parameter(torch.randn(1, 5, 9))

    def forward(self, input_ids, attention_mask=None):
        self.seen = input_ids.detach().clone()
        return SimpleNamespace(logits=self.logits)


class PaddingProbeModel(torch.nn.Module):
    def __init__(self, incorrect_in_fp32=False):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(3., dtype=torch.bfloat16))
        self.incorrect_in_fp32 = incorrect_in_fp32

    def forward(self, input_ids, logits_to_keep=0, **kwargs):
        batch, length = input_ids.shape
        width = logits_to_keep or length
        values = torch.zeros(batch, width, 9, dtype=self.anchor.dtype)
        values[..., 1] = 10.
        values[..., 2] = input_ids[:, -1, None] * .01
        if batch > 1 and (self.anchor.dtype == torch.bfloat16 or self.incorrect_in_fp32):
            values[..., 2] += .34
        return SimpleNamespace(logits=values)


class MDLMPilotTests(unittest.TestCase):
    def test_fixed512_preserves_program_and_supervises_padding(self):
        tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/qwen2_5_coder_mdlm", local_files_only=True)
        protocol = json.loads((ROOT / "configs/qwen_coder_gsm8k.json").read_text())
        rows = [default_sft_map_fn({"messages": make_messages(question,
                    "def simple_math_problem():\n    return 4", protocol)}, tokenizer=tokenizer)
                for question in ("What is 2+2?", "Some context. " * 12 + "What is 2+2?")]
        features = [{key: row[key] for key in ("input_ids", "labels")} for row in rows]
        collator = AuditedCollator(tokenizer, padding="max_length", max_length=512)
        batch = collator(copy.deepcopy(features))
        self.assertEqual(list(batch["input_ids"].shape), [2, 512])
        self.assertNotIn("attention_mask", batch)
        expected_padding = 0
        for i, row in enumerate(rows):
            length = len(row["input_ids"])
            self.assertEqual(batch["input_ids"][i, :length].tolist(), row["input_ids"])
            self.assertEqual(batch["labels"][i, :length].tolist(), row["labels"])
            self.assertTrue((batch["labels"][i, :row["prompt_len"]] == -100).all())
            self.assertTrue((batch["input_ids"][i, length:] == tokenizer.pad_token_id).all())
            self.assertTrue((batch["labels"][i, length:] == tokenizer.pad_token_id).all())
            expected_padding += 512 - length
        self.assertEqual(collator.counts["pad_target_tokens"], expected_padding)
        self.assertEqual(collator.counts["target_tokens"], sum(512-r["prompt_len"] for r in rows))
        with self.assertRaisesRegex(ValueError, "refusing to truncate"):
            collator([{"input_ids": [1] * 513, "labels": [1] * 513}])

    def test_fixed_padding_config_does_not_relax_other_controls(self):
        base = json.loads((ROOT / "configs/tinygsm_mdlm_pilot.json").read_text())
        fixed = json.loads((ROOT / "configs/tinygsm_mdlm_lora_fixed512.json").read_text())
        validate_training_config(fixed, base, allow_padding_change=True)
        with self.assertRaises(ValueError):
            validate_training_config(fixed, base)
        for key, value in (("training_padding", "invalid"), ("max_sequence_length", 768),
                           ("max_response_tokens", 512), ("weight_decay", .01)):
            with self.assertRaises(ValueError):
                validate_training_config(dict(fixed, **{key: value}), base, allow_padding_change=True)

    def test_generation_failure_keeps_raw_outputs(self):
        tokenizer = SimpleNamespace(pad_token_id=0, mask_token_id=63, eos_token_id=2,
                                    decode=lambda ids, **kwargs: "generated program")
        rows = [dict(row_id=0, source_row_id=7, prompt_ids=[1, 5], question="Question", answer="42")]
        protocol = dict(batch_size=1, max_new_tokens=4, scoring_timeout_seconds=.1)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "validation"
            with patch("train_mdlm.generate", return_value=([[7, 8, 2, 0]], 4)), \
                    patch("train_mdlm.execute_batch", side_effect=RuntimeError("scorer failed")):
                with self.assertRaisesRegex(RuntimeError, "scorer failed"):
                    evaluate_generation(None, tokenizer, rows, protocol, out, 1)
            saved = json.loads((out / "generations.jsonl").read_text())
            self.assertEqual(saved["output_ids"], [7, 8, 2, 0])
            self.assertEqual(saved["row_id"], 0)
            self.assertFalse((out / "metrics.json").exists())

    def test_generation_failure_leaves_resumable_checkpoint(self):
        class FailingMonitor(Monitor):
            def run_generation(self, state, metrics):
                raise RuntimeError("simulated generation failure")

        model_path = ROOT / "models/qwen2_5_coder_mdlm"
        register_checkpoint(model_path)
        cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 32, 64, 1
        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 2, 1, 16
        cfg.layer_types, cfg.max_window_layers = ["full_attention"], 1
        cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id = 64, 1, 2, 0
        cfg.use_cache = False
        model = AutoModelForMaskedLM.from_config(cfg, attn_implementation="sdpa").float()
        rows = [{"input_ids": [1, 7, 8, 9, 2], "labels": [-100, 7, 8, 9, 2]}] * 4
        tokenizer = SimpleNamespace(padding_side="right", mask_token_id=63,
                                    save_pretrained=lambda path: None)
        with tempfile.TemporaryDirectory() as directory:
            args = MDLMConfig(output_dir=directory, use_cpu=True, bf16=False, report_to=[],
                              max_steps=2, per_device_train_batch_size=1, per_device_eval_batch_size=1,
                              eval_strategy="steps", eval_steps=1, save_strategy="steps", save_steps=1,
                              save_only_model=False,
                              prediction_loss_only=True, label_names=["labels"], disable_tqdm=True)
            trainer = PilotMDLMTrainer(model=model, args=args, processing_class=tokenizer,
                                      train_dataset=rows, eval_dataset=rows)
            trainer.add_callback(FailingMonitor(Path(directory), trainer, [], tokenizer, {},
                                               SimpleNamespace(counts={}), "full"))
            with self.assertRaisesRegex(RuntimeError, "simulated generation failure"):
                trainer.train()
            checkpoint = Path(directory) / "checkpoint-1"
            for filename in ("model.safetensors", "optimizer.pt", "scheduler.pt",
                             "rng_state.pth", "trainer_state.json"):
                self.assertTrue((checkpoint / filename).is_file(), filename)
            self.assertEqual(json.loads((checkpoint / "trainer_state.json").read_text())["global_step"], 1)
            restored = AutoModelForMaskedLM.from_pretrained(checkpoint, trust_remote_code=False,
                                                           local_files_only=True)
            for name, parameter in model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[name], parameter)
            resume_args = MDLMConfig(output_dir=directory, use_cpu=True, bf16=False, report_to=[],
                                    max_steps=2, per_device_train_batch_size=1, eval_strategy="no",
                                    save_strategy="no", disable_tqdm=True)
            resumed = PilotMDLMTrainer(model=restored, args=resume_args, processing_class=tokenizer,
                                       train_dataset=rows)
            resumed.train(resume_from_checkpoint=str(checkpoint))
            self.assertEqual(resumed.state.global_step, 2)

    def test_padding_roundoff_requires_fp32_verification_and_restores_dtype(self):
        model = PaddingProbeModel()
        tokenizer = SimpleNamespace(pad_token_id=0, mask_token_id=7, encode=lambda *a, **k: [6])
        checks = check_model(model, tokenizer, [[1, 2], [1, 2, 3, 4]], "cpu")
        self.assertGreater(checks["padding_max_logit_difference"], .25)
        self.assertLess(checks["padding_fp32_reference_max_difference"], 1e-4)
        self.assertEqual(model.anchor.dtype, torch.bfloat16)
        self.assertEqual(model.anchor.item(), 3.)
        self.assertTrue(model.anchor.requires_grad)

    def test_real_padding_error_still_fails_and_restores_dtype(self):
        model = PaddingProbeModel(incorrect_in_fp32=True)
        tokenizer = SimpleNamespace(pad_token_id=0, mask_token_id=7, encode=lambda *a, **k: [6])
        with self.assertRaises(AssertionError):
            check_model(model, tokenizer, [[1, 2], [1, 2, 3, 4]], "cpu")
        self.assertEqual(model.anchor.dtype, torch.bfloat16)

    def test_full_finetune_uses_same_prepared_data_and_protocol(self):
        base = json.loads((ROOT / "configs/tinygsm_mdlm_pilot.json").read_text())
        full = json.loads((ROOT / "configs/tinygsm_mdlm_full_pilot.json").read_text())
        validate_training_config(full, base)
        for key, value in (("seed", 3), ("max_response_tokens", 512), ("train_examples", 10)):
            changed = dict(full, **{key: value})
            with self.assertRaises(ValueError):
                validate_training_config(changed, base)

    def test_reference_is_unchanged(self):
        self.assertEqual(verify_reference()["commit"], "ca176752fbceec49c6b4777a2c18ae88e4eb10ed")
        self.assertIs(PilotMDLMTrainer.compute_loss, MDLMTrainer.compute_loss)

    def test_native_masked_same_position_loss_and_gradients(self):
        trainer = object.__new__(PilotMDLMTrainer)
        trainer.processing_class = SimpleNamespace(padding_side="right", mask_token_id=8)
        trainer.right_shift_logits = False
        trainer.scheduler = LinearAlphaScheduler()
        trainer.time_epsilon = 0.001
        trainer.loss_weight_type = "scheduler"
        trainer.loss_norm_type = "token"
        trainer.meter = SimpleNamespace(update=lambda **kwargs: None)
        model = RecordingModel()
        ids = torch.tensor([[1, 2, 3, 4, 0]])
        labels = torch.tensor([[-100, -100, 3, 4, 0]])
        with patch("torch.rand", side_effect=[torch.tensor([0.5]), torch.tensor([[0., 0., 0., .9, 0.]])]):
            loss = trainer.compute_loss(model, {"input_ids": ids, "labels": labels})
        self.assertEqual(model.seen.tolist(), [[1, 2, 8, 4, 8]])
        expected = torch.nn.functional.cross_entropy(model.logits[0, [2, 4]], ids[0, [2, 4]], reduction="sum") / (3 * 0.5005)
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(model.logits.grad[0, [0, 1, 3]].abs().sum().item(), 0.)
        self.assertGreater(model.logits.grad[0, [2, 4]].abs().sum().item(), 0.)
        self.assertEqual(ids.tolist(), [[1, 2, 3, 4, 0]])

    def test_prompt_template_and_intentional_padding_targets(self):
        tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/qwen2_5_coder_mdlm", local_files_only=True)
        protocol = json.loads((ROOT / "configs/qwen_coder_gsm8k.json").read_text())
        examples = []
        for question in ("How much is 2+2?", "This is a longer question. " * 5):
            messages = make_messages(question, "def simple_math_problem():\n    return 4", protocol)
            row = default_sft_map_fn({"messages": messages}, tokenizer=tokenizer)
            prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
            self.assertEqual(row["input_ids"][:row["prompt_len"]], prompt)
            self.assertTrue(all(x == -100 for x in row["labels"][:len(prompt)]))
            self.assertIn(tokenizer.eos_token_id, row["labels"][len(prompt):])
            examples.append({key: row[key] for key in ("input_ids", "labels")})
        original_length = len(examples[0]["input_ids"])
        batch = AuditedCollator(tokenizer)(copy.deepcopy(examples))
        self.assertNotIn("attention_mask", batch)
        self.assertTrue((batch["labels"][0, original_length:] == tokenizer.pad_token_id).all())
        self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)

    def test_cached_truncation_is_rejected(self):
        legacy = Tokenizer.from_file(str(ROOT / "../PUMA/data/tiny_gsm_pilot/tokenizer/tokenizer.json"))
        question = "What is 2+2?"
        code = "def simple_math_problem():\n    return 4"
        prefix = legacy.encode(question, add_special_tokens=False).ids + legacy.encode("\n", add_special_tokens=False).ids
        raw = prefix + legacy.encode(code, add_special_tokens=False).ids
        ids = np.array(raw + [151643] * 4)
        mask = np.arange(len(ids)) < len(prefix)
        self.assertEqual(recover_pair(ids, mask, 151643, legacy), (question, code))
        with self.assertRaisesRegex(ValueError, "possibly_truncated"):
            recover_pair(ids[:-3], mask[:-3], 151643, legacy)

    def test_actual_model_lora_backward_save_reload(self):
        from peft import LoraConfig, PeftModel, get_peft_model
        model_path = ROOT / "models/qwen2_5_coder_mdlm"
        register_checkpoint(model_path)
        cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 32, 64, 1
        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 2, 1, 16
        cfg.layer_types, cfg.max_window_layers = ["full_attention"], 1
        cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id = 64, 1, 2, 0
        cfg.use_cache = False
        base = AutoModelForMaskedLM.from_config(cfg, attn_implementation="sdpa")
        original = copy.deepcopy(base.state_dict())
        model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules="all-linear", lora_dropout=0))
        with tempfile.TemporaryDirectory() as directory:
            args = MDLMConfig(output_dir=directory, use_cpu=True, bf16=False, report_to=[],
                              eval_strategy="no", gradient_accumulation_steps=2, save_strategy="no")
            trainer = PilotMDLMTrainer(model=model, args=args,
                                      processing_class=SimpleNamespace(padding_side="right", mask_token_id=63))
            self.assertFalse(trainer.model_accepts_loss_kwargs)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
            torch.manual_seed(123)
            batch = {"input_ids": torch.tensor([[1, 7, 8, 9, 2]]), "labels": torch.tensor([[-100, 7, 8, 9, 2]])}
            loss = trainer.compute_loss(model, batch)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters() if p.requires_grad))
            opt.step()
            model.eval()
            expected = model(input_ids=batch["input_ids"]).logits.detach()
            model.save_pretrained(directory)
            fresh = AutoModelForMaskedLM.from_config(cfg, attn_implementation="sdpa")
            fresh.load_state_dict(original)
            restored = PeftModel.from_pretrained(fresh, directory).eval()
            torch.testing.assert_close(restored(input_ids=batch["input_ids"]).logits, expected)

    def test_actual_model_full_backward_save_reload(self):
        model_path = ROOT / "models/qwen2_5_coder_mdlm"
        register_checkpoint(model_path)
        cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
        cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers = 32, 64, 1
        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 2, 1, 16
        cfg.layer_types, cfg.max_window_layers = ["full_attention"], 1
        cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id = 64, 1, 2, 0
        cfg.use_cache = False
        model = AutoModelForMaskedLM.from_config(cfg, attn_implementation="sdpa").float()
        self.assertTrue(all(p.requires_grad and p.dtype == torch.float32 for p in model.parameters()))
        original = model.get_input_embeddings().weight.detach().clone()
        with tempfile.TemporaryDirectory() as directory:
            args = MDLMConfig(output_dir=directory, use_cpu=True, bf16=False, report_to=[],
                              eval_strategy="no", gradient_accumulation_steps=2, save_strategy="no")
            trainer = PilotMDLMTrainer(model=model, args=args,
                                      processing_class=SimpleNamespace(padding_side="right", mask_token_id=63))
            opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
            torch.manual_seed(123)
            batch = {"input_ids": torch.tensor([[1, 7, 8, 9, 2]]), "labels": torch.tensor([[-100, 7, 8, 9, 2]])}
            loss = trainer.compute_loss(model, batch)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(model.get_input_embeddings().weight.grad.abs().sum().item(), 0)
            opt.step()
            self.assertFalse(torch.equal(original, model.get_input_embeddings().weight))
            self.assertTrue(all(state["exp_avg"].dtype == torch.float32 for state in opt.state.values()))
            model.eval()
            expected = model(input_ids=batch["input_ids"]).logits.detach()
            model.save_pretrained(directory)
            restored = AutoModelForMaskedLM.from_pretrained(directory, trust_remote_code=False,
                         local_files_only=True, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
            torch.testing.assert_close(restored(input_ids=batch["input_ids"]).logits, expected)


if __name__ == "__main__":
    unittest.main()
