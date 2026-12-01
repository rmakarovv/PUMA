#!/usr/bin/env python3
"""Evaluate the pinned Qwen-Coder MDLM on the frozen GSM8K code protocol."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
from decoder import generate, pack_prompts, trim_completion
from model_loader import register_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def load_protocol(path):
    """Only allow the decoding factors to differ from the verified baseline."""
    base = json.loads((ROOT / "configs/qwen_coder_gsm8k.json").read_text())
    cfg = json.loads(Path(path).read_text())
    allowed = {"max_new_tokens", "diffusion_layout", "block_size", "max_total_tokens"}
    changed = {key for key in set(base) | set(cfg) if base.get(key) != cfg.get(key)}
    if changed - allowed:
        raise ValueError(f"Non-decoding protocol changes: {sorted(changed - allowed)}")
    budget = cfg["max_new_tokens"]
    total_budget = cfg.get("max_total_tokens")
    if total_budget is not None:
        if not isinstance(total_budget, int) or isinstance(total_budget, bool) or total_budget < 1:
            raise ValueError("Total budget must be a positive integer")
        if budget is not None or cfg["diffusion_layout"] != "full" or cfg.get("block_size") is not None:
            raise ValueError("Fixed total length requires full decoding and no separate response budget")
    elif not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError("Response budget must be a positive integer")
    if cfg["diffusion_layout"] == "full":
        if cfg.get("block_size") is not None:
            raise ValueError("Full-sequence decoding cannot have a block size")
    elif cfg["diffusion_layout"] == "block":
        block = cfg.get("block_size")
        if not isinstance(block, int) or isinstance(block, bool) or block < 1 or budget % block:
            raise ValueError("Block size must be a positive integer dividing the response budget")
    else:
        raise ValueError("Unknown diffusion layout")
    return cfg


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2) + "\n")
    temporary.replace(path)


def wilson_interval(correct, total):
    if not total:
        return [0., 1.]
    z = 1.959963984540054
    p = correct / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [center - half, center + half]


def execute_batch(rows, timeout, diagnostics_dir=None):
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1")
    # Fixed scorer/protocol: do not silently change parsers when answers are weak.
    stdout, stderr, returncode = "", "", None
    try:
        with tempfile.TemporaryDirectory(prefix="gsm8k-score-") as directory:
            process = subprocess.run(
                [sys.executable, "-I", str(ROOT / "scripts/score_batch.py")],
                input=json.dumps({"rows": rows, "timeout": timeout}),
                text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=directory,
                env=environment, timeout=30 + len(rows) * timeout, check=False)
        stdout, stderr, returncode = process.stdout, process.stderr, process.returncode
        if returncode:
            raise RuntimeError(f"Scorer exited with status {returncode}")
        result = json.loads(stdout)
        if not isinstance(result, list) or [r["row_id"] for r in result] != [r["row_id"] for r in rows]:
            raise RuntimeError("Scorer returned missing or reordered rows")
        return result
    except (RuntimeError, ValueError, KeyError, TypeError, subprocess.TimeoutExpired) as exc:
        if isinstance(exc, subprocess.TimeoutExpired):
            stdout, stderr = exc.stdout or "", exc.stderr or ""
        stdout = stdout.decode(errors="replace") if isinstance(stdout, bytes) else stdout
        stderr = stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
        detail = dict(error=str(exc), returncode=returncode, stderr=stderr[-16000:],
                      stdout_tail=stdout[-16000:], rows=rows, timeout=timeout)
        if diagnostics_dir is not None:
            atomic_json(Path(diagnostics_dir) / "scoring_failure.json", detail)
        raise RuntimeError(f"Answer scoring failed: {exc}\n{stderr[-4000:]}") from exc


@torch.no_grad()
def check_model(model, tokenizer, prompts, device):
    """Validate full attention, same-position logits and padding before scoring."""
    chosen = [prompts[0], prompts[-1]]
    ids, attention, positions = pack_prompts(chosen, 4, tokenizer.pad_token_id,
                                           tokenizer.mask_token_id, device)
    full = model(input_ids=ids, attention_mask=attention, position_ids=positions,
                 use_cache=False).logits
    tail = model(input_ids=ids, attention_mask=attention, position_ids=positions,
                 use_cache=False, logits_to_keep=4).logits
    torch.testing.assert_close(tail.float(), full[:, -4:].float(), rtol=0.02, atol=0.25)
    single, single_mask, single_pos = pack_prompts([chosen[0]], 4, tokenizer.pad_token_id,
                                                 tokenizer.mask_token_id, device)
    alone = model(input_ids=single, attention_mask=single_mask, position_ids=single_pos,
                  use_cache=False, logits_to_keep=4).logits
    padding_max_error = (alone[0].float() - tail[0].float()).abs().max().item()
    top1_agreement = (alone[0].argmax(-1) == tail[0].argmax(-1)).float().mean().item()
    # BF16 batched GEMM kernels can differ. Preserve the original tolerance;
    # accept an exception only if top-1 agrees, the difference is bounded, and
    # the same actual model passes a much tighter padding check in FP32.
    fp32_padding_max_error = None
    try:
        torch.testing.assert_close(alone[0].float(), tail[0].float(), rtol=0.02, atol=0.25)
    except AssertionError:
        if padding_max_error > 0.5 or top1_agreement != 1.0:
            raise
        parameter_dtypes = {name: tensor.dtype for name, tensor in model.named_parameters()}
        buffer_dtypes = {name: tensor.dtype for name, tensor in model.named_buffers()}
        try:
            model.float()
            with torch.autocast(device_type=ids.device.type, enabled=False):
                reference_batch = model(input_ids=ids, attention_mask=attention, position_ids=positions,
                                        use_cache=False, logits_to_keep=4).logits.float()
                reference_single = model(input_ids=single, attention_mask=single_mask, position_ids=single_pos,
                                         use_cache=False, logits_to_keep=4).logits.float()
            fp32_padding_max_error = (reference_single[0] - reference_batch[0]).abs().max().item()
            torch.testing.assert_close(reference_single[0], reference_batch[0], rtol=1e-4, atol=1e-4)
        finally:
            # No optimizer exists during training preflight; keep every original
            # parameter object, value, requires_grad flag and storage precision.
            originals = [(tensor, parameter_dtypes[name]) for name, tensor in model.named_parameters()]
            originals += [(tensor, buffer_dtypes[name]) for name, tensor in model.named_buffers()]
            for tensor, dtype in originals:
                if tensor.dtype != dtype:
                    tensor.data = tensor.data.to(dtype=dtype)
    changed_ids = ids.clone()
    changed_ids[:, -1] = tokenizer.encode("42", add_special_tokens=False)[0]
    changed = model(input_ids=changed_ids, attention_mask=attention, position_ids=positions,
                    use_cache=False, logits_to_keep=4).logits
    future_effect = (changed[:, 0].float() - tail[:, 0].float()).abs().max().item()
    if future_effect < 1e-4:
        raise RuntimeError("Future-token change did not affect earlier logits; check bidirectional attention")
    return {"same_position_logits_verified": True, "padding_max_logit_difference": padding_max_error,
            "padding_probe_top1_agreement": top1_agreement,
            "padding_fp32_reference_max_difference": fp32_padding_max_error,
            "future_token_effect_on_earlier_logits": future_effect}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/qwen_coder_gsm8k.json")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--adapter", type=Path, help="Local LoRA adapter on the pinned base model")
    weights.add_argument("--checkpoint", type=Path, help="Local full fine-tuned checkpoint from the same base")
    args = parser.parse_args()
    if args.out_dir.exists():
        parser.error("Use a fresh output directory")
    cfg_path = args.config.resolve()
    cfg = load_protocol(cfg_path)
    prepared = json.loads((ROOT / "data/prepared.json").read_text())
    # Hash verification includes the 1.3GB weights, custom code, tokenizer, data,
    # configuration and frozen scorer, and runs only on the allocated node.
    for filename, expected in prepared["sha256"].items():
        if sha256(filename) != expected:
            raise RuntimeError(f"Prepared artifact changed: {filename}")
    for package, version in prepared["packages"].items():
        if importlib.metadata.version(package) != version:
            raise RuntimeError(f"Environment changed since preparation: {package}")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one allocated CUDA GPU is required")
    if cfg["temperature"] != 0 or cfg["guidance_scale"] != 0:
        raise ValueError("This decoder implements greedy sampling without CFG")
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    args.out_dir.mkdir(parents=True)
    source_dir = args.out_dir / "source"
    source_dir.mkdir()
    for path in list((ROOT / "scripts").glob("*.py")) + [ROOT / "vendor/puma_scoring.py"]:
        shutil.copy2(path, source_dir / path.name)
    shutil.copy2(cfg_path, args.out_dir / "config.json")
    shutil.copy2(ROOT / "data/prepared.json", args.out_dir / "prepared.json")
    model_path = ROOT / cfg["model_directory"]
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    register_checkpoint(model_path)
    checkpoint_info = None
    load_path = model_path
    if args.checkpoint is not None:
        load_path = args.checkpoint.resolve()
        provenance = json.loads((load_path / "training_provenance.json").read_text())
        if provenance["training_mode"] != "full" or provenance["base_model_revision"] != cfg["model_revision"]:
            raise RuntimeError("Full checkpoint provenance differs from the pinned base")
        original_config = json.loads((model_path / "config.json").read_text())
        saved_config = json.loads((load_path / "config.json").read_text())
        structural = ["model_type", "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                      "num_attention_heads", "num_key_value_heads", "tie_word_embeddings",
                      "rope_theta", "max_position_embeddings", "layer_types"]
        if any(original_config.get(key) != saved_config.get(key) for key in structural):
            raise RuntimeError("Full checkpoint architecture differs from the base")
        checkpoint_info = {"path": str(load_path), "provenance": provenance, "sha256": {
            p.name: sha256(p) for p in load_path.iterdir()
            if p.suffix == ".safetensors" or p.name in {"config.json", "model.safetensors.index.json"}}}
    model, loading_info = AutoModelForMaskedLM.from_pretrained(
        load_path, trust_remote_code=False, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation=cfg["attention_implementation"], output_loading_info=True)
    if any(loading_info.get(name) for name in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Checkpoint did not load exactly: {loading_info}")
    adapter_info = None
    if args.adapter is not None:
        from peft import PeftModel
        adapter_path = args.adapter.resolve()
        adapter_config = json.loads((adapter_path / "adapter_config.json").read_text())
        if Path(adapter_config["base_model_name_or_path"]).resolve() != model_path.resolve():
            raise RuntimeError("Adapter refers to a different base checkpoint")
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        adapter_info = {"path": str(adapter_path), "sha256": {
            p.name: sha256(p) for p in adapter_path.iterdir()
            if p.name in {"adapter_config.json", "adapter_model.safetensors"}}}
    model = model.to("cuda:0").eval()
    model.config.use_cache = False
    model.requires_grad_(False)
    rows = [json.loads(line) for line in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()]
    if len(rows) != cfg["expected_examples"] or len({r["row_id"] for r in rows}) != len(rows):
        raise RuntimeError("Missing or duplicate test questions")
    # This order uses only input lengths. It is fixed and documented, not selected by accuracy.
    rows.sort(key=lambda row: (len(row["prompt_ids"]), row["row_id"]))
    for row in rows:
        total_length = cfg.get("max_total_tokens") or len(row["prompt_ids"]) + cfg["max_new_tokens"]
        if cfg.get("max_total_tokens") is not None and len(row["prompt_ids"]) >= total_length:
            raise RuntimeError("Prompt leaves no response space; no silent truncation")
        if total_length > model.config.max_position_embeddings:
            raise RuntimeError("Input would exceed model context; no silent truncation")
    checks = check_model(model, tokenizer, [r["prompt_ids"] for r in rows], "cuda:0")
    atomic_json(args.out_dir / "preflight.json", checks)
    runtime = {"slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": platform.node(),
               "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
               "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
               "model_parameters": sum(p.numel() for p in model.parameters()),
               "config_sha256": sha256(cfg_path),
               "weights": ("full fine-tuned checkpoint; no EMA" if checkpoint_info else
                           "fine-tuned LoRA adapter; no EMA" if adapter_info else
                           "released pretrained checkpoint; no fine-tuning or EMA"),
               "adapter": adapter_info,
               "full_checkpoint": checkpoint_info,
               "packages": prepared["packages"], "source_sha256": {p.name: sha256(p) for p in source_dir.iterdir()}}
    atomic_json(args.out_dir / "runtime.json", runtime)
    print("PREFLIGHT", json.dumps(dict(runtime=runtime, checks=checks)), flush=True)
    stop_ids = {tokenizer.eos_token_id, tokenizer.pad_token_id}
    predictions = []
    started = time.monotonic()
    generation_seconds = 0.
    forward_calls = 0
    with open(args.out_dir / "predictions.jsonl", "w", buffering=1) as stream, \
            open(args.out_dir / "generations.jsonl", "w", buffering=1) as raw_stream:
        for start in range(0, len(rows), cfg["batch_size"]):
            batch = rows[start:start + cfg["batch_size"]]
            torch.cuda.synchronize()
            before = time.monotonic()
            outputs, steps = generate(
                model, [row["prompt_ids"] for row in batch], generation_length=cfg["max_new_tokens"],
                unmasking_num=cfg["unmasking_num"], pad_id=tokenizer.pad_token_id,
                mask_id=tokenizer.mask_token_id, device="cuda:0", block_size=cfg.get("block_size"),
                total_length=cfg.get("max_total_tokens"))
            torch.cuda.synchronize()
            batch_seconds = time.monotonic() - before
            generation_seconds += batch_seconds
            forward_calls += steps
            saved = []
            for row, ids in zip(batch, outputs):
                trimmed, stopped = trim_completion(ids, stop_ids)
                saved.append({"row_id": row["row_id"], "question": row["question"], "answer": row["answer"],
                              "completion": tokenizer.decode(trimmed, skip_special_tokens=True),
                              "raw_completion": tokenizer.decode(ids, skip_special_tokens=False),
                              "output_ids": ids, "prompt_tokens": len(row["prompt_ids"]),
                              "completion_tokens_before_stop": len(trimmed), "has_stop_token": stopped,
                              "denoising_steps": steps})
            for row in saved:
                raw_stream.write(json.dumps(row) + "\n")
            scored = execute_batch(saved, cfg["scoring_timeout_seconds"], args.out_dir)
            for row, score in zip(saved, scored):
                if row["row_id"] != score["row_id"]:
                    raise RuntimeError("Scorer reordered examples")
                row.update(score)
                predictions.append(row)
                stream.write(json.dumps(row) + "\n")
            counts = Counter(row["status"] for row in predictions)
            total = len(predictions)
            elapsed = time.monotonic() - started
            status = {"complete": total == len(rows), "examples": total,
                      "expected_examples": len(rows), "correct": counts["correct"],
                      "accuracy": counts["correct"] / total,
                      "accuracy_wilson_95": wilson_interval(counts["correct"], total),
                      "status_counts": dict(counts),
                      "numeric_program_rate": sum(r["predicted_number"] is not None for r in predictions) / total,
                      "syntax_valid_rate": sum(r["syntax_valid_after_extraction"] for r in predictions) / total,
                      "no_stop_token_rate": sum(not r["has_stop_token"] for r in predictions) / total,
                      "mean_completion_tokens": sum(r["completion_tokens_before_stop"] for r in predictions) / total,
                      "elapsed_seconds": elapsed, "generation_seconds": generation_seconds,
                      "batched_forward_calls": forward_calls,
                      "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
                      "estimated_remaining_seconds": elapsed / total * (len(rows) - total),
                      "note": "Intermediate rows are length-sorted; final full-set score is the benchmark."}
            atomic_json(args.out_dir / "progress.json", status)
            print(f"PROGRESS {total}/{len(rows)} correct={counts['correct']} accuracy={100 * status['accuracy']:.2f}% "
                  f"batch_seconds={batch_seconds:.1f} remaining_minutes={status['estimated_remaining_seconds']/60:.1f}", flush=True)
    if {r["row_id"] for r in predictions} != set(range(cfg["expected_examples"])):
        raise RuntimeError("Incomplete final test coverage")
    atomic_json(args.out_dir / "metrics.json", dict(status, protocol=cfg, runtime=runtime))
    label = "fine-tuned model" if adapter_info or checkpoint_info else "baseline"
    text = (f"GSM8K Python-answer {label}: {counts['correct']}/{len(rows)} = {100 * status['accuracy']:.2f}%\n"
            f"Numeric-program rate: {100 * status['numeric_program_rate']:.2f}%\n"
            f"Total evaluation time: {status['elapsed_seconds']/3600:.2f} hours\n"
            f"One deterministic completion per question; {cfg['diffusion_layout']} confidence decoding; "
            f"block_size={cfg.get('block_size')}; response_budget={cfg['max_new_tokens']}; "
            f"total_budget={cfg.get('max_total_tokens')}; {runtime['weights']}.\n")
    (args.out_dir / "RESULTS.txt").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
