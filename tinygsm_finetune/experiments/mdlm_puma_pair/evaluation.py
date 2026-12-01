"""Shard the frozen generation/scoring protocol across the two allocated GPUs."""
from collections import Counter
import json
from pathlib import Path
import time

from puma_adapter import evaluation_batches
import torch
import torch.distributed as dist
from decoder import generate, trim_completion
from evaluate import execute_batch, wilson_interval
from mdlm_support import atomic_json


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def merge_predictions(out, rows, protocol, step, split, elapsed):
    expected = sorted(row["row_id"] for row in rows)
    combined = {}
    for name in ("generations", "predictions"):
        values = sum([read_jsonl(out / f"rank_{rank}" / f"{name}.jsonl")
                      for rank in range(dist.get_world_size())], [])
        values.sort(key=lambda row: row["row_id"])
        if [row["row_id"] for row in values] != expected or len(set(expected)) != len(expected):
            raise RuntimeError(f"Missing or duplicated {split} {name}")
        with open(out / f"{name}.jsonl", "w") as stream:
            for row in values:
                stream.write(json.dumps(row) + "\n")
        combined[name] = values
    predictions = combined["predictions"]
    total = len(predictions)
    counts = Counter(row["status"] for row in predictions)
    metrics = dict(complete=True, step=step, split=split, examples=total,
                   expected_examples=len(rows), correct=counts["correct"],
                   accuracy=counts["correct"] / total,
                   accuracy_wilson_95=wilson_interval(counts["correct"], total),
                   numeric_program_rate=sum(row["predicted_number"] is not None for row in predictions) / total,
                   syntax_valid_rate=sum(row["syntax_valid_after_extraction"] for row in predictions) / total,
                   mean_completion_tokens=sum(row["completion_tokens_before_stop"] for row in predictions) / total,
                   no_stop_token_rate=sum(not row["has_stop_token"] for row in predictions) / total,
                   status_counts=dict(counts), elapsed_seconds=elapsed,
                   world_size=dist.get_world_size(), protocol=protocol)
    atomic_json(out / "metrics.json", metrics)
    return metrics


@torch.inference_mode()
def evaluate_distributed(model, tokenizer, rows, protocol, out, step, split, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    out = Path(out)
    local_out = out / f"rank_{rank}"
    local_out.mkdir(parents=True, exist_ok=False)
    batches = evaluation_batches(rows, protocol["batch_size"], rank, world)
    count = correct = 0
    started = time.monotonic()
    model.eval()
    with open(local_out / "generations.jsonl", "w", buffering=1) as raw, \
            open(local_out / "predictions.jsonl", "w", buffering=1) as scored_stream:
        for batch in batches:
            outputs, calls = generate(
                model, [row["prompt_ids"] for row in batch],
                generation_length=protocol["max_new_tokens"],
                total_length=protocol.get("max_total_tokens"), unmasking_num=protocol["unmasking_num"],
                pad_id=tokenizer.pad_token_id, mask_id=tokenizer.mask_token_id, device=device)
            saved = []
            for row, ids in zip(batch, outputs):
                trimmed, stopped = trim_completion(ids, {tokenizer.eos_token_id, tokenizer.pad_token_id})
                result = dict(row_id=row["row_id"], source_row_id=row.get("source_row_id"),
                              question=row["question"], answer=row["answer"], output_ids=ids,
                              completion=tokenizer.decode(trimmed, skip_special_tokens=True),
                              raw_completion=tokenizer.decode(ids, skip_special_tokens=False),
                              completion_tokens_before_stop=len(trimmed), has_stop_token=stopped,
                              denoising_steps=calls)
                saved.append(result)
                raw.write(json.dumps(result) + "\n")
            scores = execute_batch(saved, protocol["scoring_timeout_seconds"], local_out)
            if len(scores) != len(saved):
                raise RuntimeError("Scorer returned an incomplete batch")
            for row, score in zip(saved, scores):
                if row["row_id"] != score["row_id"]:
                    raise RuntimeError("Scorer changed row order")
                row.update(score)
                scored_stream.write(json.dumps(row) + "\n")
                count += 1
                correct += row["status"] == "correct"
            atomic_json(local_out / "progress.json", dict(
                step=step, rank=rank, examples=count, correct=correct,
                expected_examples=sum(map(len, batches)), elapsed_seconds=time.monotonic() - started))
            if count % 64 == 0:
                print(f"EVALUATION rank={rank} split={split} step={step} examples={count} correct={correct}", flush=True)
    dist.barrier()
    result = [None]
    if rank == 0:
        result[0] = merge_predictions(out, rows, protocol, step, split, time.monotonic() - started)
        print("EVALUATION_RESULT", json.dumps(result[0]), flush=True)
    dist.broadcast_object_list(result, src=0)
    return result[0]
