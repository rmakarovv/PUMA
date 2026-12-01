#!/usr/bin/env python3
"""Download pinned artifacts and check GSM8K identity on a CPU allocation."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor"))
from puma_scoring import extract_gsm8k_final_answer
from model_loader import register_checkpoint


def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def main():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, AutoConfig, AutoModelForMaskedLM
    config_path = ROOT / "configs/qwen_coder_gsm8k.json"
    cfg = json.loads(config_path.read_text())
    model_path = ROOT / cfg["model_directory"]
    snapshot_download(
        repo_id=cfg["model_id"], revision=cfg["model_revision"],
        local_dir=model_path, max_workers=4,
        allow_patterns=["*.json", "*.jinja", "*.py", "*.safetensors", "*.txt"],
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    assert tokenizer.mask_token_id is not None
    assert len({tokenizer.mask_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id}) == 3
    assert tokenizer.chat_template

    raw_path = ROOT / "data/gsm8k_test_official.jsonl"
    with urllib.request.urlopen(cfg["dataset_url"], timeout=60) as response:
        raw_path.write_bytes(response.read())
    examples = [json.loads(line) for line in raw_path.read_text().splitlines()]
    assert len(examples) == cfg["expected_examples"]
    legacy = json.loads(Path(cfg["legacy_test_cache"]).read_text())
    # Read the frozen tokenizer directly: its Transformers 5 metadata is not
    # compatible with this checkpoint's Transformers 4 runtime.
    from tokenizers import Tokenizer
    legacy_tokenizer = Tokenizer.from_file(str(Path(cfg["legacy_tokenizer"]) / "tokenizer.json"))
    assert len(legacy) == len(examples)
    records = []
    for row_id, (example, previous) in enumerate(zip(examples, legacy)):
        question = example["question"].strip()
        gold = extract_gsm8k_final_answer(example["answer"])
        old_prompt = legacy_tokenizer.encode(question, add_special_tokens=False).ids
        old_prompt += legacy_tokenizer.encode("\n", add_special_tokens=False).ids
        old_prompt = old_prompt[:511]
        assert previous["input_ids"] == old_prompt + [151644] * (512 - len(old_prompt)), row_id
        assert gold == previous["answer"], row_id
        messages = [
            {"role": "system", "content": cfg["system_prompt"]},
            {"role": "user", "content": question + cfg["user_suffix"]},
        ]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        assert tokenizer.mask_token_id not in ids
        records.append({"row_id": row_id, "question": question, "answer": gold,
                        "messages": messages, "prompt_ids": ids})
    target = ROOT / "data/gsm8k_test.jsonl"
    target.write_text("".join(json.dumps(row) + "\n" for row in records))

    # Test custom model compatibility without allocating the real model on CPU.
    import torch
    register_checkpoint(model_path)
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    model_config.hidden_size = 32
    model_config.intermediate_size = 64
    model_config.num_hidden_layers = 1
    model_config.num_attention_heads = 2
    model_config.num_key_value_heads = 1
    model_config.head_dim = 16
    model_config.layer_types = ["full_attention"]
    model_config.max_window_layers = 1
    model_config.vocab_size = 64
    model_config.bos_token_id = 1
    model_config.eos_token_id = 2
    model_config.pad_token_id = 0
    model_config.use_cache = False
    miniature = AutoModelForMaskedLM.from_config(model_config, trust_remote_code=False,
                                                attn_implementation="sdpa").eval()
    with torch.inference_mode():
        probe = miniature(torch.tensor([[1, 3, 4, 5]]), attention_mask=torch.ones(1, 4),
                          use_cache=False).logits
    assert probe.shape == (1, 4, 64) and torch.isfinite(probe).all()

    files = [config_path, raw_path, target, Path(cfg["legacy_test_cache"]),
             ROOT / "vendor/puma_scoring.py"]
    files.extend(path for path in model_path.iterdir() if path.is_file())
    manifest = {
        "model_id": cfg["model_id"], "model_revision": cfg["model_revision"],
        "dataset_revision": cfg["dataset_revision"], "examples": len(records),
        "all_questions_and_answers_match_legacy": True,
        "prompt_lengths": {"min": min(len(r["prompt_ids"]) for r in records),
                           "max": max(len(r["prompt_ids"]) for r in records)},
        "special_tokens": {"mask": tokenizer.mask_token_id, "eos": tokenizer.eos_token_id,
                           "pad": tokenizer.pad_token_id},
        "python": platform.python_version(),
        "packages": {n: importlib.metadata.version(n) for n in
                     ["torch", "transformers", "tokenizers", "huggingface-hub", "numpy", "safetensors"]},
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sha256": {str(p): digest(p) for p in files},
    }
    (ROOT / "data/prepared.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
