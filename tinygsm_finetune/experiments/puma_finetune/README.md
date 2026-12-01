# PUMA fine-tuning on two A100-40GB GPUs

Isolated integration of the existing PUMA stream with the pinned dLLM/Hugging
Face training infrastructure. The first GPU smoke was submitted as **258763**;
CPU integration verification **258756** passed. Large training is not submitted.

## Smoke configuration

- Released Qwen2.5-Coder-0.5B-Instruct MDLM, revision
  `a284e895a6248256baf2f60502e54aba61b24c1a`; full fine-tuning from that checkpoint.
- Existing frozen 50,000 TinyGSM training rows; seed 2026; native chat prompts.
- 512 **total** positions, including prompt, answer, chat terminator and supervised
  native terminal padding. Prompts are never masked or supervised. No packing.
- Two DDP workers, one per allocated GPU. Microbatch 16 per GPU, accumulation 8,
  effective batch **256**. FP32 master weights, BF16 compute, activation checkpointing.
- LR 2e-5, warmup 10 updates, cosine schedule, weight decay 0, grad norm cap 1.
  These are inherited full-fine-tuning pilot settings, not the paper's from-scratch LR.
- **64 updates / 16,384 sequence-state presentations**. These are not 16,384 fresh
  problems. The stream logs fresh-row draws and distinct rows loaded separately.
- PUMA confidence selection plus collapse above **0.9**. Selected positions reveal
  the ground-truth token, including when a high-confidence prediction is wrong.
- Original TinyGSM K schedule: nominal quota **42** initially (512/42 rounded to
  **12 stages**), decreasing by 3 every 30,000 optimizer steps to 12. There is no
  K change within the smoke or proposed 10,000-update run. It is not 42 stages.
- No EMA, matching the existing fine-tuning setup. PUMA's fine-tuning example also
  omits EMA; its 125M TinyGSM pretraining results use EMA.

## Training integration

`progressive_reference.py` is an unchanged snapshot of our audited local PUMA
implementation. `ORIGIN.json` records its repository revision, local changes and
SHA-256. It includes exact stream consumption and immediate replacement of fully
collapsed chains.

`puma_adapter.py` maintains **128 persistent chains per rank**, visited in eight
microbatches. All chains advance once after the optimizer step, using logits from
those same forwards. No inference rollout is added. Holding the buffer across
accumulation also avoids initializing eight separate small, stage-biased buffers.

The loss is the reference PUMA mean masked-token NLL per sequence. Fused cross
entropy and chunked FP32 confidence normalization avoid storing full vocabulary
probabilities across microbatches. CPU tests compare losses, gradients and chain
trajectories to the reference exactly within floating-point tolerance. This loss
normalization differs from the previous dLLM sampled-time `1/t` token normalization;
an eventual controlled MDLM-versus-PUMA comparison must account for that difference.

Source rows are split into disjoint rank shards and shuffled independently each
epoch. Resumable checkpoints include model, optimizer, scheduler, all rank RNGs,
and each rank's PUMA buffer, stage indices, source cursor and accounting counters.
The CPU integration test resumes through a K transition and verifies bitwise
identical final weights and stream state. `PUMATrainer.train(resume_from_checkpoint=...)`
supports this exact resume; the initial smoke launcher deliberately refuses to
overwrite an existing run.

## GSM8K monitoring

Paper-like TinyGSM evaluation: **512 total tokens**, full-sequence diffusion,
greedy highest-confidence token predictions, **two reveals per iteration**,
temperature zero, no correctness oracle, no inference-time collapse. The existing
frozen Python-program prompt and bounded numeric-answer scorer are reused. Native
Qwen chat prompts differ from the paper's from-scratch tokenizer/model setup.

The smoke evaluates a fixed, seed-selected **128-question GSM8K subset at steps
0 and 32**, then the **complete 1,319-question test set at step 64**. The final
128-question score is extracted from that complete evaluation for a matched
monitoring curve. The subset is an engineering check, not a precise quality estimate.

For a large run, use **all 1,319 questions at step 0, every 2,000 updates, and at
the end**. This is test-set monitoring, as requested, without GSM8K-based checkpoint
selection. The 256 TinyGSM holdout rows remain excluded from training. The loader
verifies the existing prepared-data and frozen-test hashes before training.

The primary protocol differs from the earlier one-reveal evaluation. Do not label
accuracy differences between those protocols as training gains.

## Outputs and operation

Run directory: `runs/puma_smoke_20260918/gpu`.

- `throughput.jsonl`: state presentations, fresh draws, unique loaded rows,
  per-update time, masked content/padding losses and confidence correctness.
- `vram_rank_*.jsonl`: both GPUs' allocated/reserved/physical usage, UUIDs and
  foreign-process checks, with the evaluation model resident during training.
- `gsm8k/step_*/`: raw generations, per-question scored predictions and metrics.
- `gsm8k_monitor_curve.json`, `gsm8k_full_curve.json`, `gsm8k_curve.png/.pdf`.
- `checkpoint-final/`: resumable final checkpoint; first saved as
  `training/checkpoint-64/` before final generation, then renamed after evaluation.
- `capacity_24h.json`, `REPORT.md`: estimates recomputed from measured PUMA timing,
  fresh-row consumption and the complete GSM8K evaluation cost.

```bash
sbatch experiments/puma_finetune/verify.sbatch RUN/verification
sbatch experiments/puma_finetune/smoke.sbatch RUN/gpu \
  experiments/puma_finetune/smoke_config.json RUN/verification/passed.json
```

The smoke's explicit allocation cap is two hours. `train.sbatch` is the production
wrapper with the agreed **24-hour** cap and requires an explicit configuration;
no production job has been submitted. Both inherit GPU visibility unchanged.

Before a long run, inspect the smoke, choose a corpus size from measured refill
rates, prepare more data without changing the holdout, benchmark microbatches with
fixed effective batch 256 and initialized optimizer states, and set an appropriate
long-run learning-rate horizon/warmup. Do not extend the smoke's 64-step LR schedule.

## Preliminary 24-hour budget

The prior two-GPU full MDLM run measured **41.79 states/s** after warmup. A practical
initial target is **10,000 updates = 2,560,000 state presentations**. Six complete
GSM8K evaluations are estimated at 1.88 hours total (half the measured one-reveal
evaluation time; actual top-2 timing is pending). One hour is reserved, plus seven
minutes for checkpoints. A 20% increase in training time gives **23.41 hours**.

This is a planning assumption, not measured PUMA capacity. Source consumption
depends on collapse: one problem can supply several training states. The existing
raw cache has 1,000,000 rows before filtering; 50,000 are currently prepared for
this smoke. Expand the prepared corpus after measuring fresh-row consumption,
and distinguish fresh draws from unique rows when the stream wraps.

For 2.56 million states, average chain lengths of 3, 6 or 12 training states per
fresh problem imply approximately **853,000, 427,000 or 213,000 fresh draws**,
respectively. These are scenarios, not measurements of the current model's
collapse behavior. Very fast collapse can require still more fresh draws.

Sources: [PUMA paper](https://arxiv.org/html/2602.10314),
[official implementation](https://github.com/JaeyeonKim01/PUMA), and the local
`runs/two_gpu_full_50k_20260917` measurements. The newer paper's Dream-Coder prose
and table disagree on fixed K (15 versus 6); this experiment explicitly uses the
unambiguous TinyGSM K schedule instead.
