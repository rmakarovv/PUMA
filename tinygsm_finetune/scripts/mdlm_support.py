"""Shared adapters for the upstream MDLM pilot; imported by preparation/training."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "vendor/mdlm_reference"
sys.path.insert(0, str(REFERENCE))


def sha256(path):
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_reference():
    origin = json.loads((REFERENCE / "ORIGIN.json").read_text())
    for name, expected in origin["copied_files_sha256"].items():
        if sha256(REFERENCE / name) != expected:
            raise RuntimeError(f"Upstream reference changed: {name}")
    return origin


def question_key(question):
    return " ".join(question.casefold().split())


def validate_training_config(config, prepared_config, *, allow_padding_change=False):
    """Allow the declared LoRA/full experiment without changing prepared data."""
    allowed = {"experiment", "training_mode", "learning_rate"}
    if allow_padding_change:
        allowed.add("training_padding")
    changed = {key for key in set(config) | set(prepared_config)
               if config.get(key) != prepared_config.get(key)}
    if changed - allowed:
        raise ValueError(f"Unsupported changes from prepared pilot: {sorted(changed - allowed)}")
    if config.get("training_mode", "lora") not in {"lora", "full"}:
        raise ValueError("training_mode must be lora or full")
    if config.get("training_padding", "longest") not in {"longest", "max_length"}:
        raise ValueError("training_padding must be longest or max_length")


def execute_reference(rows):
    # Reuse the existing scorer's bounded subprocess; no code runs in the trainer.
    with tempfile.TemporaryDirectory(prefix="tinygsm-reference-") as directory:
        result = subprocess.run(
            [sys.executable, "-I", str(ROOT / "scripts/score_batch.py")],
            input=json.dumps({"rows": rows, "timeout": 1.0}), text=True,
            capture_output=True, cwd=directory, timeout=30 + len(rows), check=True)
    return json.loads(result.stdout)


def make_messages(question, code, protocol):
    return [
        {"role": "system", "content": protocol["system_prompt"]},
        {"role": "user", "content": question + protocol["user_suffix"]},
        {"role": "assistant", "content": code},
    ]
