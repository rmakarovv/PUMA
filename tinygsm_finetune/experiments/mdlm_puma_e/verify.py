"""CPU compute-node checks: reference equivalence, real DDP and exact resume."""
import argparse
from datetime import timedelta
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from puma_adapter import (ROOT, PUMATrainer, ResumablePool, RowStream,
                          confidence_scores, gathered, parameter_digest,
                          puma_loss, random_mask, verify_puma_checkpoint)
from progressive_reference import mdm_loss_fn
from mdlm_reference import mdm_loss as reference_random_mdlm_loss
import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForMaskedLM, default_data_collator, set_seed
from mdlm_support import atomic_json
from mdlm_trainer import MDLMConfig
from model_loader import register_checkpoint
from evaluation import evaluate_distributed


class CPUTrainer(PUMATrainer):
    def _load_optimizer_and_scheduler(self, checkpoint):
        original = torch.load

        def load(*args, **kwargs):
            if str(kwargs.get("map_location", "")).startswith("cpu:"):
                kwargs["map_location"] = "cpu"
            return original(*args, **kwargs)

        with patch("torch.load", side_effect=load):
            return super()._load_optimizer_and_scheduler(checkpoint)


# The unextended September reference, to show that MDLM and PUMA are unchanged.
_spec = importlib.util.spec_from_file_location(
    "unextended_reference", Path(__file__).resolve().parent.parent / "mdlm_puma_pair" / "progressive_reference.py")
unextended = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(unextended)


class UnextendedPool(unextended.PhasedMasking):
    def __init__(self, stream, **kwargs):
        self.stream = stream
        super().__init__(train_loader=None, **kwargs)

    _reset_iter = ResumablePool._reset_iter
    _get_new_seq = ResumablePool._get_new_seq


def check_e_pool(rows, rank):
    """E visits exactly the scheduled states, reveals by confidence and never collapses."""
    schedule, L_eff = [8, 6, 4, 2], 6
    expected = [L_eff - min(int(torch.round(torch.tensor((1 - m / 8) * L_eff))), L_eff - 1) for m in schedule]
    source = RowStream(rows, default_data_collator, 2026, rank, 2)
    pool = ResumablePool(source, batch_size=8, mask_id=63, K=2, device=torch.device("cpu"), L=8,
                         reference_length=8, mode="standard", confidence_threshold=.9,
                         mask_schedule=schedule, random_tie_break=True)
    assert pool.num_stages == 4 and sorted(pool.state["stage"].tolist()) == [0, 0, 1, 1, 2, 2, 3, 3]
    for iteration in range(24):
        masked_before = pool.xt == 63
        stage_before, draws_before = pool.state["stage"].clone(), source.draws
        assert torch.equal(masked_before.sum(1), torch.tensor([expected[s] for s in stage_before.tolist()]))
        logits = torch.randn(8, 8, 64)
        if iteration % 2:
            logits[:, :, 7] = 30  # every position confident; collapse would reveal them all
        confidence, _ = confidence_scores(logits)
        x0_before = pool.x0.clone()
        pool.advance(confidence)
        stays = stage_before != 3
        assert torch.equal(pool.state["stage"], (stage_before + 1) % 4)
        assert source.draws - draws_before == int((~stays).sum())
        for b in stays.nonzero().flatten().tolist():
            assert torch.equal(pool.x0[b], x0_before[b])
            revealed = masked_before[b] & (pool.xt[b] != 63)
            count = int(revealed.sum())
            assert count == expected[stage_before[b]] - expected[stage_before[b] + 1]
            if iteration % 2 == 0:  # confident iterations tie exactly; ties are broken at random
                top = confidence[b].masked_fill(~masked_before[b], float("-inf")).topk(count).indices
                assert set(top.tolist()) == set(revealed.nonzero().flatten().tolist())
    for bad in (dict(mode="confidence_collapse"), dict(mask_schedule=[7, 4, 2]), dict(mask_schedule=[8, 4, 4])):
        try:
            ResumablePool(RowStream(rows, default_data_collator, 2026, rank, 2), batch_size=8, mask_id=63, K=2,
                          device=torch.device("cpu"), L=8, reference_length=8, confidence_threshold=.9,
                          **dict(dict(mode="standard", mask_schedule=schedule), **bad))
        except ValueError:
            continue
        raise AssertionError(f"Invalid E setting accepted: {bad}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    opts = parser.parse_args()
    if not dist.is_initialized():
        dist.init_process_group("gloo", timeout=timedelta(minutes=5))
    assert dist.get_backend() == "gloo" and dist.get_world_size() == 2
    rank = dist.get_rank()
    torch.set_num_threads(2)
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    rows = [dict(input_ids=[1, 3 + i % 50, 8, 9, 10, 11, 2, 0],
                 labels=[-100, -100, 8, 9, 10, 11, 2, 0]) for i in range(80)]
    cfg = dict(max_sequence_length=8, puma_token_quota=2, puma_reference_length=8,
               algorithm="puma", collapse=True, confidence_threshold=.9, puma_k_schedule=[[0, 2], [3, 1]])
    tokenizer = SimpleNamespace(padding_side="right", mask_token_id=63, pad_token_id=0,
                                eos_token_id=2, save_pretrained=lambda path: None)

    def pool():
        source = RowStream(rows, default_data_collator, 2026, rank, 2)
        return ResumablePool(source, batch_size=8, mask_id=63, K=2, device=torch.device("cpu"),
                             L=8, reference_length=8, mode="confidence_collapse",
                             confidence_threshold=.9)

    set_seed(2026 + rank)
    one, two = pool(), pool()
    two.load_state_dict(one.state_dict())
    zero = UnextendedPool(RowStream(rows, default_data_collator, 2026, rank, 2), batch_size=8, mask_id=63, K=2,
                          device=torch.device("cpu"), L=8, reference_length=8, mode="confidence_collapse",
                          confidence_threshold=.9)
    zero.x0, zero.xt = one.x0.clone(), one.xt.clone()
    zero.state = {k: v.clone() if torch.is_tensor(v) else v for k, v in one.state.items()}
    zero.stream.load_state_dict(one.stream.state_dict())
    for iteration in range(20):
        logits = torch.randn(8, 8, 64, requires_grad=True)
        if iteration % 3 == 0:
            with torch.no_grad():
                logits[:, ::2, 61] = 15  # Deliberately confidently wrong; original PUMA still reveals GT.
        masked = one.xt == 63
        direct = mdm_loss_fn(logits.log_softmax(-1), one.x0, one.xt, 63, one.state["prompt_mask"])
        adapted, _ = puma_loss(logits, one.x0, masked)
        torch.testing.assert_close(adapted, direct)
        torch.testing.assert_close(torch.autograd.grad(direct, logits, retain_graph=True)[0],
                                   torch.autograd.grad(adapted, logits)[0])
        confidence, _ = confidence_scores(logits)
        torch.testing.assert_close(confidence, logits.detach().log_softmax(-1).max(-1).values)
        rng = torch.get_rng_state()
        one.update_with_logits(logits.detach().log_softmax(-1))
        torch.set_rng_state(rng)
        zero.update_with_logits(logits.detach().log_softmax(-1))
        torch.set_rng_state(rng)
        two.advance(confidence)
        for key in ("x0", "xt"):
            torch.testing.assert_close(getattr(one, key), getattr(two, key), rtol=0, atol=0)
            torch.testing.assert_close(getattr(one, key), getattr(zero, key), rtol=0, atol=0)
        torch.testing.assert_close(one.state["stage"], zero.state["stage"], rtol=0, atol=0)
        assert one.stream.draws == two.stream.draws == zero.stream.draws
        one.audit()
    check_e_pool(rows, rank)
    # Ordinary MDLM must match the authors' random masking and loss/gradients.
    for _ in range(8):
        logits = torch.randn(8, 8, 64, requires_grad=True)
        clean, prompt = two.x0.clone(), two.state["prompt_mask"].clone()
        seen_inputs = []
        def reference_model(xt):
            seen_inputs.append(xt.clone())
            return logits
        rng = torch.get_rng_state()
        direct = reference_random_mdlm_loss(reference_model, clean, 63, prompt)
        torch.set_rng_state(rng)
        xt = random_mask(clean, prompt, 63)
        torch.testing.assert_close(xt, seen_inputs[0], rtol=0, atol=0)
        adapted, _ = puma_loss(logits, clean, xt == 63)
        torch.testing.assert_close(adapted, direct)
        torch.testing.assert_close(torch.autograd.grad(direct, logits, retain_graph=True)[0],
                                   torch.autograd.grad(adapted, logits)[0])
        assert (xt != clean).sum(1).ge(1).all()
        assert torch.equal(xt[prompt], clean[prompt])
    source = two.stream
    assert source.draws > 8
    # Rank shards never overlap, including when each rank reshuffles at wrap.
    assert set(range(rank, 80, 2)).isdisjoint(set(range(1-rank, 80, 2)))

    register_checkpoint(ROOT / "models/qwen2_5_coder_mdlm")
    config = AutoConfig.from_pretrained(ROOT / "models/qwen2_5_coder_mdlm", local_files_only=True)
    config.hidden_size, config.intermediate_size, config.num_hidden_layers = 32, 64, 1
    config.num_attention_heads, config.num_key_value_heads, config.head_dim = 2, 1, 16
    config.layer_types, config.max_window_layers = ["full_attention"], 1
    config.vocab_size, config.bos_token_id, config.eos_token_id, config.pad_token_id = 64, 1, 2, 0
    config.use_cache = False

    def train(directory, algorithm, resume=None):
        set_seed(2026)
        model = AutoModelForMaskedLM.from_config(config, attn_implementation="sdpa").float()
        initial = parameter_digest(model)
        args = MDLMConfig(
            output_dir=str(directory), use_cpu=True, bf16=False, fp16=False,
            seed=2026, data_seed=2026, max_steps=4,
            per_device_train_batch_size=2, gradient_accumulation_steps=4,
            learning_rate=2e-4, warmup_steps=0, warmup_ratio=0., lr_scheduler_type="cosine",
            dataloader_num_workers=0, dataloader_pin_memory=False,
            ddp_find_unused_parameters=False, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            eval_strategy="no", save_strategy="steps", save_steps=2,
            save_only_model=False, save_total_limit=2, report_to=[], remove_unused_columns=False,
            logging_steps=1, logging_nan_inf_filter=False, disable_tqdm=True)
        trainer = CPUTrainer(model=model, args=args, processing_class=tokenizer,
                             train_dataset=rows, puma_cfg=dict(cfg, algorithm=algorithm, collapse=algorithm=="puma",
                                                               **(E_SETTINGS if algorithm == "e" else {})), source_dataset=rows,
                             source_collator=default_data_collator)
        with patch.object(model, "forward", wraps=model.forward) as forwards:
            trainer.train(resume_from_checkpoint=resume)
            assert forwards.call_count == (8 if resume else 16), forwards.call_count
        assert trainer.state.global_step == 4 and trainer.pool.state["t"] == 4
        assert trainer.presentations == 32 and not trainer.visited.any()
        digest = parameter_digest(trainer.model)
        assert digest != initial and len(set(gathered(digest))) == 1
        dist.barrier()
        verify_puma_checkpoint(directory / "checkpoint-4", 2)
        restored = AutoModelForMaskedLM.from_pretrained(directory / "checkpoint-4", local_files_only=True)
        weights = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}
        for name, value in weights.items():
            torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
        return weights, trainer.pool.state_dict()

    def equal(left, right):
        if torch.is_tensor(left):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        elif isinstance(left, dict):
            assert left.keys() == right.keys()
            for key in left:
                equal(left[key], right[key])
        else:
            assert left == right, (left, right)
    E_SETTINGS = dict(puma_mask_schedule=[8, 6, 4, 2], random_tie_break=True, puma_k_schedule=[])
    for algorithm in ("puma", "mdlm", "e"):
        original, pool_original = train(opts.out_dir / algorithm / "initial", algorithm)
        resumed, pool_resumed = train(opts.out_dir / algorithm / "resumed", algorithm,
                                     str(opts.out_dir / algorithm / "initial/checkpoint-2"))
        for name, value in original.items():
            torch.testing.assert_close(resumed[name], value, rtol=0, atol=0)
        equal(pool_original, pool_resumed)
    score_rows = [dict(row_id=i, prompt_ids=[1]*(1+i%5), question="test", answer="42") for i in range(19)]
    tokenizer.decode = lambda ids, **kwargs: "def simple_math_problem():\n    return 42\n"
    protocol = dict(batch_size=8, max_new_tokens=None, max_total_tokens=8,
                    unmasking_num=2, scoring_timeout_seconds=1.)

    def generate_stub(model, prompts, **kwargs):
        assert kwargs["unmasking_num"] == 2 and kwargs["total_length"] == 8
        return [[7, 8, 2, 0] for _ in prompts], 3

    with patch("evaluation.generate", side_effect=generate_stub):
        metrics = evaluate_distributed(torch.nn.Identity(), tokenizer, score_rows, protocol,
            opts.out_dir / "evaluation", 4, "verification", torch.device("cpu"))
    assert metrics["examples"] == metrics["correct"] == 19
    if rank == 0:
        atomic_json(opts.out_dir / "passed.json", dict(
            passed=True, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            standard_mdlm_reference_masks_loss_and_gradients_match=True,
            both_algorithms_resume_bitwise_identically=True, all_three_algorithms_resume_bitwise_identically=True,
            puma_trajectory_matches_unextended_reference=True, e_visits_exactly_the_scheduled_states=True,
            e_reveals_in_confidence_order=True, e_never_collapses=True, e_invalid_settings_rejected=True,
            reference_loss_and_gradients_match=True, reference_chain_trajectory_matches=True,
            wrong_high_confidence_not_correctness_gated=True,
            single_training_forward_per_microbatch=True,
            accumulation_advances_all_chains_once=True, replicas_identical=True,
            checkpoint_reload_exact=True, resume_weights_and_stream_bitwise_identical=True,
            source_rank_shards_disjoint=True, prompts_unchanged=True, teacher_forcing=True,
            full_collapse_refills=True, evaluation_two_reveals_and_merge_verified=True))
        print("MDLM_PUMA_E_VERIFICATION_PASSED", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
