# Matched MDLM and PUMA fine-tuning

Two full fine-tuning jobs, each requesting **2 A100-40GB GPUs for 24 hours**.
Run root: `runs/mdlm_puma_pair_20260918`.

| Job | Slurm ID | Purpose |
| --- | --- | --- |
| Data preparation | 258956 | Expand the frozen corpus to 800,000 training examples |
| CPU integration verification | 258957 | Both algorithms, reference equivalence, DDP and exact resume |
| GPU microbatch benchmark | 258969 | Both algorithms at microbatches 16 and 32, effective batch 256 |
| MDLM training | **258975** | Ordinary random masking |
| PUMA training | **258976** | Confidence progressive unmasking with collapse at 0.9 |
| Final comparison plot | 258983 | Runs after both training jobs terminate; includes any partial curves |

Both training jobs have `afterok` dependencies on data preparation and the GPU
benchmark. Failed prerequisites invalidate the training jobs instead of starting
an unverified run. The launcher additionally checks the CPU verification and the
benchmark plan. Completed verification job IDs need not remain in Slurm's controller
for these artifact checks to work.

## Matched setup

- Both start from the same **released** 494M-parameter Qwen2.5-Coder MDLM checkpoint,
  revision `a284e895a6248256baf2f60502e54aba61b24c1a`. Neither continues the smoke's weights.
- Full fine-tuning, seed 2026, sequence length **512 total positions**, native Qwen
  chat format, supervised terminal padding, no packing, no EMA.
- Same **800,000** normalized-question-deduplicated TinyGSM rows selected from the
  existing one-million-row cache. Preparation reuses the original 50,000-example
  prefix and the exact original 256-example holdout. It checks that neither changes.
  As before, examples must fit 512 total positions and the existing 256-token answer
  filter; there is no truncation. Normalized exact GSM8K question overlaps are excluded.
- Effective batch **256**, two DDP processes, FP32 master weights and BF16 compute,
  activation checkpointing, AdamW LR **2e-5**, weight decay 0, grad norm cap 1.
- A common optimizer-step budget, capped at **18,000 updates / 4,608,000 state
  presentations**. The benchmark finalizes this budget using the slower method,
  allowing 15% extra training time, full evaluations, checkpoint costs and a one-hour
  reserve. Warmup is 5% of that budget followed by a common cosine decay schedule.
- A 23-hour training/evaluation-loop guard saves a resumable checkpoint and runs
  final evaluation before the 24-hour allocation expires. Actual completed steps
  and any early wall-time stop are recorded explicitly.
- GPU visibility is inherited unchanged. Both physical UUIDs, worker processes,
  utilization and peak memory are logged. GPU sharing disqualifies benchmark
  timings used to size these jobs.

The benchmark writes the authoritative `benchmark/plan.json`, `mdlm_config.json`
and `puma_config.json` in the run root. It compares microbatch 16/accumulation 8 with
microbatch 32/accumulation 4 at the same effective batch. Each probe uses initialized
optimizer states and a resident BF16 evaluation model. CUDA OOM is a measured
failure of a candidate, not a reason to abort the known-fitting candidate. Other
errors stop the benchmark. Headroom uses peak allocated memory plus external usage;
reclaimable allocator cache is not treated as permanently occupied memory.

## What differs

**MDLM** draws fresh examples each update and independently samples a uniform
number of masked target positions from 1 to the available target length. Positions
are selected uniformly. This is the ordinary MDLM baseline from the PUMA authors'
implementation, copied to `mdlm_reference.py` and checked against the adapter.

**PUMA** retains a buffer of 128 sequences per rank and trains on their intermediate
states. All chains advance once after an accumulated optimizer update, using the
same training logits. It reveals ground-truth tokens in maximum-confidence order,
with confidence collapse above 0.9; this is not correctness-gated. K is the original
TinyGSM nominal quota 42, corresponding to 12 stages at reference length 512. Its
first scheduled decrease is at 30,000 updates, outside this experiment's budget.

Both use the **same mean masked-token NLL per sequence** and the same fused loss
implementation. This removes the loss-normalization confound present when comparing
the earlier dLLM sampled-time `1/t` baseline with the PUMA smoke. CPU verification
checks the ordinary baseline's corruption, loss and gradients against the authors'
reference, and checks PUMA's loss and state transitions against its reference.

Both log state presentations, fresh-row draws, unique rows loaded, and source-corpus
passes. PUMA revisits states of the same problem, so equal optimizer steps do not
mean equal fresh-example consumption. HF's synthetic loader `epoch` describes the
optimizer budget; use `fresh_dataset_passes` for actual corpus traversal.

## Evaluation and recovery

At step **0**, every **2,000** optimizer updates, and at the final step:

1. **TinyGSM validation:** all 256 held-out examples, with fixed random masks shared
   by both methods; log total masked NLL and separate content/padding NLL.
2. **GSM8K test:** all **1,319** questions, 512 total positions, greedy highest-confidence
   two-token reveals, temperature 0, native Qwen chat prompt, and the existing bounded
   Python numeric-answer scorer. Raw outputs and per-question results are retained.

The same protocol applies to both methods. This is test-set monitoring without
GSM8K-based checkpoint selection. It is PUMA-like evaluation of a pretrained 0.5B
model, not a reproduction of the paper's 125M from-scratch result. Prior one-reveal
scores are a different protocol.

Checkpoints are written **before** generation evaluation and contain the model,
optimizer, scheduler, per-rank RNG states, and per-rank source cursor / masking
buffer. CPU tests verify bitwise identical weights and stream state after resume
for both methods. Two recent resumable checkpoints are retained; the final checkpoint
is renamed `checkpoint-final` after final evaluation. Historical experiments are untouched.

Each arm writes `status.json`, `training_metrics.jsonl`, `throughput.jsonl`,
`vram_rank_*.jsonl`, `tinygsm_validation_curve.json`, `gsm8k_full_curve.json`, raw
`gsm8k/step_*/` outputs, a `REPORT.md`, and `validation_curve.png/.pdf`. The final
CPU job writes `comparison.png/.pdf` and `comparison.json` in the common run root.

## Verification already completed

The preceding PUMA smoke (258763) completed 64 optimizer updates and scored
**70/1,319 = 5.31%** under this two-reveal GSM8K protocol. It measured 79.5 training
states/s across two GPUs and 25.06 GiB peak allocated memory per GPU. It was an
engineering smoke, not evidence of a statistically established gain over MDLM.

The new CPU verification (258957) checks both algorithms' reference loss and
gradient equivalence, corruption/state behavior, one forward per microbatch,
identical DDP replicas, exact checkpoint reload, exact resume, and distributed
evaluation/scoring. See `verification/passed.json` for the recorded checks.
