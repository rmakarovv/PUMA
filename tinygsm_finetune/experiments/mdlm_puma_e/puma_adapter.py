"""PUMA's existing stream, integrated with the pinned dLLM/HF trainer.

The buffer has effective_batch/world_size chains. Gradient accumulation visits
each chain once; only after the optimizer step do all chains advance. Thus HF's
microbatch prefetching cannot advance chains or change recomputation inputs.
"""
from collections import Counter
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments"))

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import TrainerCallback, set_seed
from mdlm_trainer import AuditedCollator, PilotMDLMTrainer
from two_gpu.common import evaluation_batches, gathered, parameter_digest, verify_checkpoint
from progressive_reference import PhasedMasking


class RowStream:
    """Serializable, disjoint rank shards; no discarded tails or loader prefetch."""
    def __init__(self, dataset, collator, seed, rank, world):
        if len(dataset) % world:
            raise ValueError("Fresh-example corpus must be divisible by world size")
        self.dataset, self.collator = dataset, collator
        self.seed, self.rank, self.world = seed, rank, world
        self.size = len(dataset) // world
        if self.size < 1:
            raise ValueError("Empty training shard")
        self.epoch = self.offset = self.draws = 0
        self.seen = torch.zeros(self.size, dtype=torch.bool)
        self._order()

    def _order(self):
        generator = torch.Generator().manual_seed(self.seed + self.rank + self.epoch * 100003)
        self.order = torch.randperm(self.size, generator=generator)

    def take(self, n):
        selected = []
        while len(selected) < n:
            if self.offset == self.size:
                self.epoch += 1
                self.offset = 0
                self._order()
            count = min(n - len(selected), self.size - self.offset)
            indices = self.order[self.offset:self.offset + count]
            self.seen[indices] = True
            selected.extend((indices * self.world + self.rank).tolist())
            self.offset += count
        rows = [self.dataset[i] for i in selected]
        batch = self.collator([{k: row[k] for k in ("input_ids", "labels")} for row in rows])
        clean, labels = batch["input_ids"], batch["labels"]
        prompt = labels == -100
        if not torch.equal(clean[~prompt], labels[~prompt]):
            raise RuntimeError("Supervision does not match clean tokens")
        self.draws += n
        return clean, prompt

    def state_dict(self):
        return dict(seed=self.seed, rank=self.rank, world=self.world, size=self.size,
                    epoch=self.epoch, offset=self.offset, draws=self.draws,
                    seen=self.seen.clone(), collator_counts=dict(getattr(self.collator, "counts", {})))

    def load_state_dict(self, value):
        for key in ("seed", "rank", "world", "size"):
            if value[key] != getattr(self, key):
                raise ValueError(f"PUMA source resume mismatch: {key}")
        self.epoch, self.offset, self.draws = value["epoch"], value["offset"], value["draws"]
        self.seen = value["seen"].cpu().clone()
        if hasattr(self.collator, "counts"):
            self.collator.counts = Counter(value["collator_counts"])
        self._order()


class ResumablePool(PhasedMasking):
    def __init__(self, stream, **kwargs):
        self.stream = stream
        super().__init__(train_loader=None, **kwargs)

    def _reset_iter(self):
        pass  # RowStream has an exact serializable cursor, with no pending batch.

    def _get_new_seq(self, n):
        clean, prompt = self.stream.take(n)
        if (clean == self.mask_id).any() or ((~prompt).sum(1) < 2).any():
            raise ValueError("Invalid clean sequence for a PUMA chain")
        return clean.to(self.device), prompt.to(self.device)

    def advance(self, confidence):
        if self.reveal_score != "confidence" or confidence.shape != self.xt.shape:
            raise ValueError("This adapter accepts confidence scores only")
        # The unchanged reference only takes max(-1) for confidence selection.
        # Supplying precomputed log(max p) as a singleton last dimension avoids
        # retaining B*L*V probabilities across accumulated microbatches. It is
        # mathematically the same score, not a one-class model distribution.
        self.update_with_logits(confidence.unsqueeze(-1), arm_init=False)
        self.audit()

    def audit(self):
        prompt = self.state["prompt_mask"]
        if not torch.equal(self.xt[prompt], self.x0[prompt]):
            raise RuntimeError("PUMA changed the prompt")
        visible = self.xt != self.mask_id
        if not torch.equal(self.xt[visible], self.x0[visible]):
            raise RuntimeError("PUMA revealed a prediction instead of ground truth")
        if not (self.xt == self.mask_id).any(1).all():
            raise RuntimeError("PUMA left a fully revealed chain in the training buffer")

    def state_dict(self):
        return dict(K=self.K, reference_length=self.reference_length,
                    mode=self.mode, confidence_threshold=self.confidence_threshold,
                    mask_schedule=self.mask_schedule, random_tie_break=self.random_tie_break,
                    x0=self.x0.cpu(), xt=self.xt.cpu(),
                    state={k: v.cpu() if torch.is_tensor(v) else v for k, v in self.state.items()},
                    source=self.stream.state_dict())

    def load_state_dict(self, value):
        for key in ("reference_length", "mode", "confidence_threshold", "mask_schedule", "random_tie_break"):
            if value[key] != getattr(self, key):
                raise ValueError(f"PUMA buffer resume mismatch: {key}")
        if value["x0"].shape != self.x0.shape:
            raise ValueError("PUMA resume requires the same buffer size")
        self._configure_stage_partition(value["K"])
        self.x0, self.xt = value["x0"].to(self.device), value["xt"].to(self.device)
        self.state = {k: v.to(self.device) if torch.is_tensor(v) else v for k, v in value["state"].items()}
        self.stream.load_state_dict(value["source"])
        self.audit()


def random_mask(clean, prompt, mask_id, generator=None):
    """The original PUMA repository's ordinary MDLM corruption, unchanged.

    Uniformly sample 1..L_eff masked positions, then a uniform subset of that
    size. Loss is mean masked-token NLL per sequence, identical in both arms.
    """
    batch, length = clean.shape
    effective = length - prompt.sum(1, keepdim=True)
    num_mask = torch.floor(torch.rand(batch, 1, device=clean.device, generator=generator) * effective.clamp(min=1)).long() + 1
    scores = torch.rand((batch, length), device=clean.device, generator=generator).masked_fill(prompt, float("inf")).argsort(1)
    masked = scores.argsort(1) < num_mask
    return torch.where(masked, mask_id, clean)


class RandomMaskingPool(ResumablePool):
    """Ordinary MDLM: fresh data and fresh independent masks at every update."""
    def _initialize_pool(self):
        self.x0, prompt = self._get_new_seq(self.batch_size)
        self.state["prompt_mask"] = prompt
        self.state["L_eff"] = (~prompt).sum(1)
        self.state["stage"].zero_()
        self.xt = random_mask(self.x0, prompt, self.mask_id)

    def advance(self, confidence):
        self._initialize_pool()
        self.state["t"] += 1
        self.audit()


def puma_loss(logits, clean, masked):
    """Reference mdm_loss_fn, using fused CE and identical per-sequence weights."""
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), clean.reshape(-1),
                          reduction="none").reshape_as(clean)
    loss = ((nll * masked).sum(1) / masked.sum(1).clamp_min(1)).mean()
    return loss, nll


@torch.no_grad()
def confidence_scores(logits):
    # Normalize in FP32 without a second full-vocabulary FP32 allocation.
    confidence, predictions = [], []
    flat = logits.detach().reshape(-1, logits.shape[-1])
    for part in flat.split(128):
        part = part.float()
        best, predicted = part.max(-1)
        confidence.append(best - part.logsumexp(-1))
        predictions.append(predicted)
    return (torch.cat(confidence).reshape(logits.shape[:2]),
            torch.cat(predictions).reshape(logits.shape[:2]))


class Slots(Dataset):
    def __init__(self, pool_size, steps):
        self.pool_size, self.steps = pool_size, steps

    def __len__(self):
        return self.pool_size * self.steps

    def __getitem__(self, index):
        return {"slot": index % self.pool_size}


class SlotLoader(DataLoader):
    def set_epoch(self, epoch):
        pass


class AdvancePool(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_end(self, args, state, control, **kwargs):
        trainer = self.trainer
        if not trainer.visited.all():
            raise RuntimeError("Optimizer update did not visit every PUMA chain exactly once")
        if not torch.isfinite(trainer.pending_confidence).all():
            raise RuntimeError("Non-finite PUMA confidence")
        trainer.pool.advance(trainer.pending_confidence)
        for start, quota in (trainer.puma_cfg["puma_k_schedule"]
                             if trainer.puma_cfg["algorithm"] == "puma" else []):
            if start == state.global_step and quota != trainer.pool.K:
                # Preserve chains; assign their actual stage under the new partition.
                trainer.pool._configure_stage_partition(quota)
                trainer.pool.state["stage"] = trainer.pool.calculate_stage(trainer.pool.xt)
        trainer.visited.zero_()


class PUMATrainer(PilotMDLMTrainer):
    def __init__(self, *args, puma_cfg, source_dataset, source_collator=None, **kwargs):
        self.puma_cfg = puma_cfg
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False
        self.pool_size = self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps
        set_seed(self.args.seed + self.args.process_index)
        collator = source_collator or AuditedCollator(
            self.processing_class, padding="max_length", max_length=puma_cfg["max_sequence_length"])
        self.source = RowStream(source_dataset, collator, self.args.seed,
                                self.args.process_index, self.args.world_size)
        if puma_cfg["algorithm"] not in ("mdlm", "puma", "e"):
            raise ValueError("Expected mdlm, puma or e algorithm")
        # E: confidence progression on a fixed mask schedule, no collapse, random ties.
        # MDLM and PUMA pass neither option, so their pools are the original ones.
        is_e = puma_cfg["algorithm"] == "e"
        if is_e and (puma_cfg["collapse"] or puma_cfg.get("puma_k_schedule") or not puma_cfg.get("puma_mask_schedule")):
            raise ValueError("E needs a mask schedule, no collapse and no K schedule")
        if not is_e and (puma_cfg.get("puma_mask_schedule") or puma_cfg.get("random_tie_break")):
            raise ValueError("Only E uses a mask schedule or random tie-breaking")
        extra = dict(mask_schedule=puma_cfg["puma_mask_schedule"],
                     random_tie_break=puma_cfg["random_tie_break"]) if is_e else {}
        pool_class = RandomMaskingPool if puma_cfg["algorithm"] == "mdlm" else ResumablePool
        self.pool = pool_class(
            self.source, batch_size=self.pool_size, mask_id=self.processing_class.mask_token_id,
            K=puma_cfg["puma_token_quota"], device=self.args.device,
            L=puma_cfg["max_sequence_length"], reference_length=puma_cfg["puma_reference_length"],
            mode="confidence_collapse" if puma_cfg["collapse"] else "standard",
            confidence_threshold=puma_cfg["confidence_threshold"],
            eos_id=self.processing_class.eos_token_id, reveal_score="confidence", **extra)
        self.pool.audit()
        self.pending_confidence = torch.empty_like(self.pool.xt, dtype=torch.float32)
        self.visited = torch.zeros(self.pool_size, device=self.args.device, dtype=torch.bool)
        self.observations = Counter()
        self.presentations = 0
        self.train_dataset = Slots(self.pool_size, self.args.max_steps)
        self.add_callback(AdvancePool(self))

    def get_train_dataloader(self):
        # Already one rank-specific stream. Accelerate must not shard it again.
        return SlotLoader(self.train_dataset, batch_size=self.args.per_device_train_batch_size,
                          shuffle=False, num_workers=0, pin_memory=False,
                          generator=torch.Generator().manual_seed(self.args.seed))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        slots = inputs["slot"]
        if self.visited[slots].any() or len(torch.unique(slots)) != len(slots):
            raise RuntimeError("PUMA chain used twice before the optimizer update")
        xt, clean = self.pool.xt[slots], self.pool.x0[slots]
        masked = xt == self.processing_class.mask_token_id
        if not masked.any(1).all():
            raise RuntimeError("Empty supervised PUMA state")
        outputs = model(input_ids=xt, use_cache=False)
        loss, nll = puma_loss(outputs.logits, clean, masked)
        confidence, predictions = confidence_scores(outputs.logits)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite PUMA loss")
        self.pending_confidence[slots] = confidence
        self.visited[slots] = True
        with torch.no_grad():
            high = (confidence > math.log(self.puma_cfg["confidence_threshold"])) & masked
            content = masked & (clean != self.processing_class.pad_token_id)
            padding = masked & (clean == self.processing_class.pad_token_id)
            values = dict(masked_tokens=int(masked.sum()), content_masked_tokens=int(content.sum()),
                          padding_masked_tokens=int(padding.sum()), high_confidence_tokens=int(high.sum()),
                          high_confidence_correct=int((high & (predictions == clean)).sum()),
                          content_correct=int((content & (predictions == clean)).sum()),
                          content_nll_sum=float(nll.detach()[content].sum()),
                          padding_nll_sum=float(nll.detach()[padding].sum()))
            self.observations.update(values)
        self.presentations += len(slots)
        return (loss, outputs) if return_outputs else loss

    def _save_checkpoint(self, model, trial):
        if self.visited.any():
            raise RuntimeError("Cannot checkpoint a partially advanced PUMA buffer")
        super()._save_checkpoint(model, trial)
        path = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
        filename = path / f"puma_state_rank_{self.args.process_index}.pt"
        temporary = filename.with_suffix(".tmp")
        torch.save(dict(version=1, algorithm=self.puma_cfg["algorithm"], step=self.state.global_step, pool=self.pool.state_dict(),
                        presentations=self.presentations, observations=dict(self.observations)), temporary)
        temporary.replace(filename)
        if dist.is_initialized():
            dist.barrier()

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)
        value = torch.load(Path(resume_from_checkpoint) / f"puma_state_rank_{self.args.process_index}.pt",
                           map_location="cpu", weights_only=False)
        if value["version"] != 1:
            raise ValueError("Unknown PUMA checkpoint format")
        if value["algorithm"] != self.puma_cfg["algorithm"]:
            raise ValueError("Cannot resume a different masking algorithm")
        self.pool.load_state_dict(value["pool"])
        self.presentations = value["presentations"]
        self.observations = Counter(value["observations"])


def verify_puma_checkpoint(path, world):
    verify_checkpoint(path, world)
    for rank in range(world):
        if not (Path(path) / f"puma_state_rank_{rank}.pt").is_file():
            raise RuntimeError("Missing per-rank PUMA stream checkpoint")
