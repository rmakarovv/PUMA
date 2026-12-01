"""Thin integration fixes around dLLM's unchanged MDLMTrainer; used by train_mdlm.py."""
from collections import Counter

from mdlm_support import ROOT  # installs the pinned reference import path
from dllm.core.trainers.mdlm import MDLMConfig, MDLMTrainer
from dllm.utils.collators import NoAttentionMaskWrapper
from transformers import DataCollatorForSeq2Seq


class PilotMDLMTrainer(MDLMTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Upstream compute_loss ignores num_items_in_batch and already normalizes
        # each microbatch. HF 4.57 requires this flag to scale accumulated gradients.
        self.model_accepts_loss_kwargs = False

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # Upstream overrides HF prediction_step without moving CPU eval inputs.
        return super().prediction_step(model, self._prepare_inputs(inputs),
                                       prediction_loss_only, ignore_keys)


class AuditedCollator:
    """Upstream SFT collator, with optional fixed-length supervised padding."""
    def __init__(self, tokenizer, *, padding="longest", max_length=None):
        if padding not in {"longest", "max_length"}:
            raise ValueError("Unknown training padding strategy")
        if padding == "max_length" and (not isinstance(max_length, int) or isinstance(max_length, bool)
                                        or max_length < 1):
            raise ValueError("Fixed padding requires a positive max_length")
        if padding == "longest" and max_length is not None:
            raise ValueError("max_length is only meaningful with fixed padding")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.counts = Counter()
        self.collator = NoAttentionMaskWrapper(DataCollatorForSeq2Seq(
            tokenizer, return_tensors="pt", padding=padding, max_length=max_length,
            label_pad_token_id=tokenizer.pad_token_id))

    def __call__(self, features):
        if self.max_length is not None and any(len(row["input_ids"]) > self.max_length for row in features):
            raise ValueError("Example exceeds fixed training length; refusing to truncate")
        batch = self.collator(features)
        if self.max_length is not None and batch["input_ids"].shape[1] != self.max_length:
            raise RuntimeError("Fixed-length collator returned an unexpected sequence length")
        labels = batch["labels"]
        target = labels != -100
        self.counts.update(batches=1, target_tokens=int(target.sum()),
                           pad_target_tokens=int((target & (labels == self.tokenizer.pad_token_id)).sum()),
                           eos_target_tokens=int((target & (labels == self.tokenizer.eos_token_id)).sum()))
        return batch
