# Two-GPU ordinary MDLM pilot

Isolated full fine-tuning of the released Qwen2.5-Coder 0.5B MDLM checkpoint,
using the existing pinned dLLM loss, Hugging Face Trainer, collator, decoder and
Python scorer. The active single-GPU scripts and runs are not modified.

- Two A100-40GB GPUs on one node; one torchrun/DDP worker per GPU.
- **50,000 example presentations total**, one pass over the existing 50,000
  TinyGSM training rows. Start from the released model, not another run's weights.
- **16 examples per GPU**, eight accumulation steps: effective batch **256**.
  There are **196 optimizer updates**: 195 × 256 plus a final update of 80.
  The last accumulation group uses the existing Trainer's microbatch averaging.
- Every training sequence is 512 total positions, including the visible prompt,
  answer, terminator and supervised terminal padding. Prompts are excluded from
  masking and loss; no packing or truncation is added.
- Ordinary MDLM, full parameters in FP32 with BF16 computation, gradient
  checkpointing, learning rate 2e-5, cosine decay, zero weight decay, clip 1.
  Warmup is 10 updates (about 5%, matching the previous 100/2000 proportion).
  No collapse or EMA. This short budget is a capacity/learning pilot; it is not
  directly comparable to the older 2,000-update/effective-batch-32 schedule.
- Explicit distributed sampling prevents Accelerate from padding the final
  batch with duplicate examples. Each rank consumes exactly 25,000 examples.
- Slurm: production QoS, 16 CPU cores, 64GB host RAM, **24-hour limit**.
  This is a cap; the job exits when training and evaluation finish.

Training runs after a two-process CPU integration test with a tiny version of
the actual pinned model class. It checks DDP weight updates, exact example
counts including a partial tail, checkpoint reload, identical resumed weights,
and distributed scoring/merging. NCCL, BF16, and GPU memory are checked in the
allocated GPU job. The first two actual training updates verify identical
updated weights on both GPUs with initialized Adam states and a resident BF16
evaluation model. There is no automatic batch-size reduction if batch 16 fails.

`vram_rank_0.jsonl` and `vram_rank_1.jsonl` record allocated/reserved memory,
peak memory, whole-device used/free memory, physical GPU UUIDs and process
snapshots. Both ranks log every optimizer update; `nvidia-smi` snapshots are
recorded at least every five updates and at phase boundaries. Foreign processes
are recorded so shared-GPU timings can be identified. `throughput.jsonl` records
the slower rank's compute time and the exact global example count per update;
`training_result.json` includes overall Trainer runtime, including validation
and checkpoint overhead. GPU visibility inherited from Slurm is never changed.

Generation validation uses the existing 256 held-out TinyGSM rows at updates
0, 64, 128, 192 and 196. Checkpoints with optimizer, scheduler and each rank's
RNG state are saved **before** validation generation, including an early recovery
checkpoint at update 2. Only the most recent training checkpoint is retained.
Final weights are reloaded and evaluated on all 1,319 frozen GSM8K questions
under both existing protocols: 256 response tokens and 512 total tokens.
Each evaluation preserves the original batches, spreads whole batches across
the GPUs, and checks every question appears exactly once in merged results.
Raw generated outputs survive scorer failures. The final checkpoint and all
metrics/predictions remain under the new run folder.

Example commands, run from `tinygsm_finetune/`:

```bash
sbatch experiments/two_gpu/verify.sbatch runs/NEW_RUN/verification
# After verification passes:
sbatch experiments/two_gpu/train.sbatch \
  runs/NEW_RUN experiments/two_gpu/config.json runs/NEW_RUN/verification/passed.json
```

Each attempt needs a fresh run directory. Existing runs are never overwritten.
