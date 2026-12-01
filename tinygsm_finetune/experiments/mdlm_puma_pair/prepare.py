"""Build the TinyGSM training rows and the 256-row holdout from the pretokenized TinyGSM cache (CPU job).

Launcher: experiments/mdlm_puma_e/prepare.sbatch. The configuration is experiments/mdlm_puma_pair/prepare_config.json.
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import ast
from collections import Counter
import json
import math
import os
from pathlib import Path

import numpy as np
from datasets import Dataset, DatasetDict, load_from_disk
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from mdlm_support import (ROOT, atomic_json, execute_reference, make_messages,
                          question_key, sha256, verify_reference)
from dllm.utils.data import default_sft_map_fn


def recover_pair(ids, prompt_mask, eos_id, tokenizer):
    """Decode only demonstrably complete cached examples; reject ambiguous truncation."""
    boundary = int(prompt_mask.sum())
    if not boundary or not prompt_mask[:boundary].all() or prompt_mask[boundary:].any():
        raise ValueError("invalid_prompt_mask")
    eos = np.flatnonzero(ids == eos_id)
    if not len(eos) or eos[0] >= len(ids) - 1:
        raise ValueError("possibly_truncated_in_old_cache")
    end = int(eos[0])
    if end <= boundary or not (ids[end:] == eos_id).all():
        raise ValueError("invalid_eos_tail")
    separator = tokenizer.encode("\n", add_special_tokens=False).ids
    if ids[boundary - len(separator):boundary].tolist() != separator:
        raise ValueError("invalid_separator")
    question_ids = ids[:boundary - len(separator)].tolist()
    code_ids = ids[boundary:end].tolist()
    question = tokenizer.decode(question_ids, skip_special_tokens=False)
    code = tokenizer.decode(code_ids, skip_special_tokens=False)
    if tokenizer.encode(question, add_special_tokens=False).ids != question_ids:
        raise ValueError("question_roundtrip_failed")
    if tokenizer.encode(code, add_special_tokens=False).ids != code_ids:
        raise ValueError("code_roundtrip_failed")
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        raise ValueError("invalid_python")
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "simple_math_problem"]
    if len(functions) != 1 or functions[0].args.args or functions[0].args.posonlyargs:
        raise ValueError("missing_or_incompatible_function")
    return question, code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/tinygsm_mdlm_pilot.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    verify_reference()
    out = ROOT / cfg["data_directory"]
    if out.exists():
        manifest = json.loads((out / "prepared.json").read_text())
        if manifest["config_sha256"] != sha256(args.config):
            raise RuntimeError("Existing data was prepared with a different configuration")
        for filename, expected in manifest["sha256"].items():
            if sha256(out / filename) != expected:
                raise RuntimeError(f"Existing prepared data changed: {filename}")
        print(f"Verified existing dataset: {manifest['train_examples']} train, "
              f"{manifest['validation_examples']} validation; no files overwritten.", flush=True)
        return
    source = Path(cfg["source_directory"])
    source_manifest = json.loads((source / "source.json").read_text())
    for name, expected in source_manifest["sha256"].items():
        if sha256(source / name) != expected:
            raise RuntimeError(f"Original TinyGSM cache changed: {name}")
    protocol = json.loads((ROOT / "configs/qwen_coder_gsm8k.json").read_text())
    test_rows = [json.loads(s) for s in (ROOT / "data/gsm8k_test.jsonl").read_text().splitlines()]
    excluded = {question_key(row["question"]) for row in test_rows}
    legacy = Tokenizer.from_file(cfg["source_tokenizer"])
    tokenizer = AutoTokenizer.from_pretrained(ROOT / cfg["model_directory"], local_files_only=True)
    count, width = source_manifest["num_examples"], source_manifest["max_len"]
    ids = np.memmap(source / "labels.bin", mode="r", dtype=np.uint32, shape=(count, width))
    masks = np.memmap(source / "prompt_mask.bin", mode="r", dtype=np.uint8, shape=(count, width // 8))
    order = np.random.default_rng(cfg["seed"]).permutation(count)
    rejected = Counter()
    train, validation, seen = [], [], set()
    examined = 0
    reused = ROOT / cfg["reuse_prepared"]
    old = json.loads((reused / "prepared.json").read_text())
    for key in ("seed", "model_directory", "model_revision", "source_directory",
                "max_sequence_length", "max_response_tokens", "validation_examples"):
        if old["config"][key] != cfg[key]:
            raise ValueError(f"Cannot preserve existing split after changing {key}")
    for name, digest in old["sha256"].items():
        if sha256(reused / name) != digest:
            raise ValueError(f"Existing split changed: {name}")
    old_dataset = load_from_disk(reused / "dataset")
    train = old_dataset["train"].to_list()
    validation = [json.loads(s) for s in (reused / "validation.jsonl").read_text().splitlines()]
    seen = {question_key(row["question"]) for row in train + validation}
    examined = old["examined"]
    rejected = Counter(old["rejected"])
    print(f"REUSED {len(train)} training rows and the exact {len(validation)} held-out rows", flush=True)
    for source_id in order[examined:]:
        examined += 1
        mask = np.unpackbits(masks[source_id], bitorder="little").astype(bool)
        try:
            question, code = recover_pair(ids[source_id], mask, source_manifest["eos_id"], legacy)
        except ValueError as exc:
            rejected[str(exc)] += 1
            continue
        key = question_key(question)
        if key in excluded or key in seen:
            rejected["gsm8k_question_overlap" if key in excluded else "duplicate_question"] += 1
            continue
        messages = make_messages(question, code, protocol)
        mapped = default_sft_map_fn({"messages": messages}, tokenizer=tokenizer, mask_prompt_loss=True)
        prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
        if mapped["input_ids"][:len(prompt)] != prompt or mapped["prompt_len"] != len(prompt):
            raise RuntimeError("Training prompt differs from evaluation chat template")
        response = mapped["input_ids"][len(prompt):]
        if len(mapped["input_ids"]) > cfg["max_sequence_length"]:
            rejected["sequence_over_budget"] += 1
            continue
        if len(response) > cfg["max_response_tokens"]:
            rejected["response_over_budget"] += 1
            continue
        if tokenizer.eos_token_id not in response or tokenizer.mask_token_id in mapped["input_ids"]:
            rejected["invalid_special_tokens"] += 1
            continue
        record = dict(mapped, source_row_id=int(source_id), question=question, code=code,
                      length=len(mapped["input_ids"]), prompt_ids=prompt)
        if len(validation) < cfg["validation_examples"]:
            probe = execute_reference([{"row_id": int(source_id), "completion": code, "answer": 0}])[0]
            answer = probe["predicted_number"]
            if answer is None or not math.isfinite(answer):
                rejected["validation_reference_not_numeric"] += 1
                continue
            record.update(row_id=len(validation), answer=answer)
            validation.append(record)
        else:
            train.append(record)
        seen.add(key)
        if len(train) and len(train) % 5000 == 0:
            print(f"PREPARE train={len(train)} validation={len(validation)} examined={examined}", flush=True)
        if len(train) == cfg["train_examples"]:
            break
    if len(train) != cfg["train_examples"] or len(validation) != cfg["validation_examples"]:
        raise RuntimeError("Insufficient eligible examples")
    if [row["source_row_id"] for row in train[:old["train_examples"]]] != json.loads((reused / "train_source_ids.json").read_text()):
        raise RuntimeError("Expanded corpus changed the existing training prefix")
    validation_serialized = "".join(json.dumps(row) + "\n" for row in validation)
    if validation_serialized != (reused / "validation.jsonl").read_text():
        raise RuntimeError("Expanded corpus changed the frozen validation split")
    out.mkdir(parents=True)
    DatasetDict({"train": Dataset.from_list(train), "validation": Dataset.from_list(validation)}).save_to_disk(out / "dataset")
    for name, rows in (("validation", validation),):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (out / "train_source_ids.json").write_text(json.dumps([row["source_row_id"] for row in train]) + "\n")
    response_lengths = [row["length"] - row["prompt_len"] for row in train]
    artifact_hashes = {str(path.relative_to(out)): sha256(path) for path in out.rglob("*") if path.is_file()}
    manifest = dict(config=cfg, config_sha256=sha256(args.config), source=source_manifest,
                    source_tokenizer_sha256=sha256(cfg["source_tokenizer"]),
                    train_examples=len(train), validation_examples=len(validation), examined=examined,
                    rejected=dict(rejected), question_overlap_with_gsm8k_test=0,
                    train_validation_question_overlap=0,
                    mean_response_tokens=float(np.mean(response_lengths)),
                    response_token_percentiles=np.percentile(response_lengths, [0, 50, 90, 99, 100]).tolist(),
                    sha256=artifact_hashes, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                    note="Uniform seeded selection from the existing million-row buffer-shuffled subset. Lossless decode and retokenize; no truncation. Question deduplication is whitespace/case normalized, not semantic. Validation numeric references come from executing provided Python solutions; they are not independently verified math labels.")
    atomic_json(out / "prepared.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
