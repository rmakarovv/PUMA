"""Two-process CPU integration check for LoRA updates, frozen weights and resume."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from common import (ROOT, CountingCollator, ExactDDPTrainer, RankMaskSeed,
                    evaluation_batches, expected_updates, gathered, parameter_digest,
                    verify_checkpoint, attach_lora, check_trainable_parameters, frozen_probe_digest)
import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForMaskedLM, default_data_collator, set_seed
from mdlm_support import atomic_json
from mdlm_trainer import MDLMConfig
from model_loader import register_checkpoint
from evaluation import evaluate_distributed
from peft import PeftModel


class CPUCheckTrainer(ExactDDPTrainer):
    def _load_optimizer_and_scheduler(self, checkpoint):
        # Transformers 4.57 passes distributed CPU device "cpu:0" to torch.load;
        # this PyTorch build accepts "cpu" only. Normalize that CPU-only test
        # spelling without changing the production CUDA loading path or packages.
        original_load = torch.load

        def load(*args, **kwargs):
            if str(kwargs.get("map_location", "")).startswith("cpu:"):
                kwargs["map_location"] = "cpu"
            return original_load(*args, **kwargs)

        with patch("torch.load", side_effect=load):
            return super()._load_optimizer_and_scheduler(checkpoint)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    opts = parser.parse_args()
    # The pinned upstream logger may already initialize Accelerate/torch.distributed.
    if not dist.is_initialized():
        dist.init_process_group("gloo", timeout=timedelta(minutes=5))
    assert dist.get_backend() == "gloo"
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    torch.set_num_threads(2)
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    register_checkpoint(ROOT / "models/qwen2_5_coder_mdlm")
    config = AutoConfig.from_pretrained(ROOT / "models/qwen2_5_coder_mdlm", local_files_only=True)
    config.hidden_size, config.intermediate_size, config.num_hidden_layers = 32, 64, 1
    config.num_attention_heads, config.num_key_value_heads, config.head_dim = 2, 1, 16
    config.layer_types, config.max_window_layers = ["full_attention"], 1
    config.vocab_size, config.bos_token_id, config.eos_token_id, config.pad_token_id = 64, 1, 2, 0
    config.use_cache = False
    config._name_or_path = ""
    lora_cfg = dict(lora_rank=4, lora_alpha=8, lora_dropout=.05, lora_target_modules="all-linear")
    rows = [dict(input_ids=[1, 3 + i % 50, 8, 9, 10, 11, 2, 0],
                 labels=[-100, -100, 8, 9, 10, 11, 2, 0]) for i in range(272)]
    tokenizer = SimpleNamespace(padding_side="right", mask_token_id=63,
                                pad_token_id=0, eos_token_id=2, save_pretrained=lambda path: None)

    def train(directory, resume=None):
        set_seed(2026)
        model = attach_lora(AutoModelForMaskedLM.from_config(config, attn_implementation="sdpa").float(), lora_cfg)
        check_trainable_parameters(model)
        original_frozen = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
        initial = parameter_digest(model)
        collator = CountingCollator(default_data_collator)
        args = MDLMConfig(output_dir=str(directory), use_cpu=True, bf16=False, fp16=False,
                          seed=2026, data_seed=2026, num_train_epochs=1, max_steps=-1,
                          per_device_train_batch_size=32, gradient_accumulation_steps=4,
                          learning_rate=2e-4, warmup_steps=0, warmup_ratio=0., lr_scheduler_type="cosine",
                          dataloader_num_workers=0, dataloader_pin_memory=False,
                          ddp_find_unused_parameters=False, gradient_checkpointing=True,
                          gradient_checkpointing_kwargs={"use_reentrant": False},
                          eval_strategy="no", save_strategy="steps", save_steps=1,
                          save_only_model=False, save_total_limit=2, report_to=[],
                          logging_steps=1, logging_nan_inf_filter=False,
                          label_names=["labels"], prediction_loss_only=True, disable_tqdm=True)
        trainer = CPUCheckTrainer(model=model, args=args, processing_class=tokenizer,
                                 train_dataset=rows, data_collator=collator,
                                 callbacks=[RankMaskSeed()])
        trainer.train(resume_from_checkpoint=resume)
        assert trainer.state.global_step == expected_updates(272, 2, 32, 4) == 2
        assert collator.examples == (8 if resume else 136), collator.examples
        digest = parameter_digest(trainer.model)
        assert digest != initial
        assert len(set(gathered(digest))) == 1, "DDP replicas diverged"
        if not resume:
            indices = sum(gathered(list(trainer.exact_sampler)), [])
            assert sorted(indices) == list(range(272)), "Missing or repeated examples"
        for name, p in trainer.model.named_parameters():
            if name in original_frozen:
                torch.testing.assert_close(p, original_frozen[name], rtol=0, atol=0)
        dist.barrier()
        verify_checkpoint(directory / "checkpoint-2", 2)
        set_seed(2026)
        base = AutoModelForMaskedLM.from_config(config, attn_implementation="sdpa").float()
        restored = PeftModel.from_pretrained(base, directory / "checkpoint-2", is_trainable=False)
        for name, value in trainer.model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
        return {name: value.detach().cpu().clone() for name, value in trainer.model.state_dict().items()}

    original = train(opts.out_dir / "initial")
    resumed = train(opts.out_dir / "resumed", str(opts.out_dir / "initial/checkpoint-1"))
    for name, value in original.items():
        torch.testing.assert_close(resumed[name], value, rtol=0, atol=0)
    eval_rows = [dict(row_id=i, prompt_ids=[1] * (1 + i % 5)) for i in range(19)]
    assigned = [row["row_id"] for batch in evaluation_batches(eval_rows, 8, rank, 2) for row in batch]
    assert sorted(sum(gathered(assigned), [])) == list(range(19))
    # Exercise the distributed file merge and real bounded Python scorer. The
    # decoder is already covered by the project's protocol tests; stub token
    # generation here so this check needs neither GPU inference nor real weights.
    score_rows = [dict(row, question="Test question", answer="42" if row["row_id"] % 2 == 0 else "41")
                  for row in eval_rows]
    tokenizer.decode = lambda ids, **kwargs: "def simple_math_problem():\n    return 42\n"
    protocol = dict(batch_size=8, max_new_tokens=4, scoring_timeout_seconds=1.)

    def generate_stub(model, prompts, **kwargs):
        return [[7, 8, 2, 0] for _ in prompts], 4

    with patch("evaluation.generate", side_effect=generate_stub):
        metrics = evaluate_distributed(torch.nn.Identity(), tokenizer, score_rows, protocol,
            opts.out_dir / "evaluation", 2, "smoke", torch.device("cpu"))
        assert metrics["examples"] == 19 and metrics["correct"] == 10
        with patch("evaluation.execute_batch", side_effect=RuntimeError("test scorer failure")):
            try:
                evaluate_distributed(torch.nn.Identity(), tokenizer, score_rows, protocol,
                    opts.out_dir / "evaluation_failure", 2, "smoke", torch.device("cpu"))
            except RuntimeError as exc:
                assert str(exc) == "test scorer failure"
            else:
                raise AssertionError("Expected scorer failure")
            assert (opts.out_dir / "evaluation_failure" / f"rank_{rank}" / "generations.jsonl").stat().st_size > 0
            assert not (opts.out_dir / "evaluation_failure/metrics.json").exists()
    if rank == 0:
        atomic_json(opts.out_dir / "passed.json", dict(
            passed=True, slurm_job_id=os.environ.get("SLURM_JOB_ID"), world_size=2,
            backend="gloo", actual_pinned_model_class=True,
            examples=272, updates=2, tail_update_examples=16,
            batch_per_rank=32, accumulation_steps=4, effective_batch=256,
            exact_budget=True, synchronized_weights=True, weights_changed=True,
            all_frozen_base_weights_unchanged=True, only_lora_parameters_trainable=True,
            checkpoint_reloaded_exactly=True, resume_bitwise_identical=True,
            evaluation_shards_complete=True,
            real_scoring_and_merge=True, raw_generations_preserved_on_failure=True,
            note="CPU integration; NCCL, BF16, and VRAM are checked in the GPU job."))
        print("TWO_GPU_LORA_SMOKE_PASSED", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
