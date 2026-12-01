"""Reuse exact DDP sampling; add LoRA-specific model and checkpoint checks."""
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.two_gpu.common import (CountingCollator, ExactDDPTrainer,
    RankMaskSeed, evaluation_batches, expected_updates, gathered)
import torch
from peft import LoraConfig, get_peft_model


def attach_lora(model, cfg):
    # Same PEFT settings as the existing single-GPU LoRA experiment. PEFT keeps
    # the frozen base in its loaded dtype and promotes trainable adapters to FP32.
    return get_peft_model(model, LoraConfig(
        r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
        lora_dropout=cfg["lora_dropout"], target_modules=cfg["lora_target_modules"],
        bias="none"))


def parameter_digest(model):
    parameter = next(p for name, p in model.named_parameters()
                     if name.endswith("lora_B.default.weight"))
    return hashlib.sha256(parameter.detach().float().cpu().numpy().tobytes()).hexdigest()


def frozen_probe_digest(model):
    parameter = next(p for name, p in model.named_parameters()
                     if name.endswith("self_attn.q_proj.base_layer.weight"))
    return hashlib.sha256(parameter.detach().float().cpu().numpy().tobytes()).hexdigest()


def check_trainable_parameters(model):
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable or any(".lora_" not in name for name, p in trainable):
        raise RuntimeError("Expected only LoRA adapter parameters to be trainable")
    if any(p.dtype != torch.float32 for name, p in trainable):
        raise RuntimeError("Trainable adapter master weights must be FP32")
    return dict(total_parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for name, p in trainable),
                frozen_base_dtypes=sorted({str(p.dtype) for p in model.parameters() if not p.requires_grad}),
                adapter_master_dtype="float32", compute_dtype="bfloat16")


def verify_checkpoint(path, world_size):
    required = ["adapter_model.safetensors", "adapter_config.json", "optimizer.pt",
                "scheduler.pt", "trainer_state.json"]
    required += [f"rng_state_{rank}.pth" for rank in range(world_size)]
    for name in required:
        if not (Path(path) / name).is_file():
            raise RuntimeError(f"Missing resumable LoRA checkpoint: {Path(path) / name}")
