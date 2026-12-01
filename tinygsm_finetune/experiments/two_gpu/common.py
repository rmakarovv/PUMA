"""DDP adapters around the existing, pinned dLLM/Hugging Face trainer."""
import hashlib
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from transformers import TrainerCallback, set_seed
from mdlm_trainer import PilotMDLMTrainer


class EpochDataLoader(DataLoader):
    def set_epoch(self, epoch):
        self.sampler.set_epoch(epoch)


class CountingCollator:
    def __init__(self, collator):
        self.collator = collator
        self.examples = 0
        self.batches = 0

    def __call__(self, rows):
        batch = self.collator(rows)
        self.examples += len(rows)
        self.batches += 1
        return batch


class ExactDDPTrainer(PilotMDLMTrainer):
    """One explicitly sharded epoch, without Accelerate duplicating tail rows.

    The returned loader is already distributed; do NOT accelerator.prepare it.
    Trainer.training_step moves its CPU tensors to the rank's device. Keep
    dataloader_num_workers=0 so actual consumed examples can be audited.
    """
    def get_train_dataloader(self):
        if len(self.train_dataset) % self.args.world_size:
            raise ValueError("Exact epoch requires a budget divisible by world size")
        if self.args.dataloader_num_workers != 0:
            raise ValueError("Counting requires collating in the training process")
        dataset = self.train_dataset
        if hasattr(dataset, "column_names"):
            dataset = self._remove_unused_columns(dataset, description="training")
        sampler = DistributedSampler(dataset, num_replicas=self.args.world_size,
                                     rank=self.args.process_index, shuffle=True,
                                     seed=self.args.data_seed, drop_last=False)
        self.exact_sampler = sampler
        return EpochDataLoader(dataset, sampler=sampler, batch_size=self._train_batch_size,
                               collate_fn=self.data_collator, num_workers=0,
                               pin_memory=self.args.dataloader_pin_memory, drop_last=False)


class RankMaskSeed(TrainerCallback):
    def on_train_begin(self, args, state, control, **kwargs):
        # Distinct corruption streams, identical initialized model weights.
        # On resume Trainer restores each rank's saved RNG instead.
        if state.global_step == 0:
            set_seed(args.seed + args.process_index)


def parameter_digest(model):
    parameter = next(p for n, p in model.named_parameters()
                     if n.endswith("self_attn.q_proj.weight"))
    return hashlib.sha256(parameter.detach().float().cpu().numpy().tobytes()).hexdigest()


def gathered(value):
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return values


def verify_checkpoint(path, world_size):
    required = ["model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json"]
    required += [f"rng_state_{rank}.pth" for rank in range(world_size)]
    for name in required:
        if not (Path(path) / name).is_file():
            raise RuntimeError(f"Missing resumable checkpoint: {Path(path) / name}")


def expected_updates(examples, world_size, microbatch, accumulation):
    if examples % world_size:
        raise ValueError("Budget must be divisible by world size")
    return math.ceil(math.ceil(examples // world_size / microbatch) / accumulation)


def evaluation_batches(rows, batch_size, rank, world_size):
    # Preserve the existing single-GPU batches, including padding composition.
    ordered = sorted(rows, key=lambda row: (len(row["prompt_ids"]), row["row_id"]))
    return [ordered[start:start + batch_size]
            for i, start in enumerate(range(0, len(ordered), batch_size))
            if i % world_size == rank]
