# Two-GPU LoRA pilot, batch 32 per GPU

Adapted from the working `experiments/two_gpu` full-fine-tuning runner, with
its exact DDP sampler reused. Existing full and single-GPU LoRA runs are unchanged.

Requested setup:

- Released Qwen2.5-Coder 0.5B MDLM base, same pinned model/data revisions, seed 2026.
- One pass over the same 50,000 TinyGSM training examples; 512 total positions
  including visible prompt, supervised answer, terminator and terminal padding.
- **Two A100-40GB GPUs, batch 32 per GPU, accumulation 4 = effective batch 256**.
  Exactly 196 optimizer updates, including the final 80-example update.
- Existing LoRA recipe: rank 32, alpha 64, dropout 0.05, all linear layers;
  frozen BF16 base, FP32 trainable adapters, BF16 computation. No quantization.
  Learning rate **1e-4**, cosine decay, 10 warmup updates, weight decay 0, clip 1,
  gradient checkpointing. Ordinary MDLM loss; no collapse or EMA.
- Same held-out 256-example validation and final full 1,319-question GSM8K
  evaluations as the two-GPU full run (256 response tokens and 512 total tokens
  scored separately). Accuracy will compare the two training recipes, including
  their different learning rates, rather than isolate batch size alone.
- One node, 16 CPUs, 64GB host memory, **24-hour allocation cap**.

Before training, the same allocation benchmarks batches 16 and 32 in fresh
two-process launches. Each performs two warmup and three measured optimizer
updates, with the BF16 evaluation copy resident and generation allocations
exercised first. The job records per-GPU peak allocated/reserved/device memory,
utilization, outside processes, and throughput. Requested batch 32 is selected
when both GPUs retain at least 2 GiB estimated headroom and are uncontended.
Otherwise batch 16 with accumulation 8 is used if its check passed. If neither
fits, or a probe fails for a reason other than CUDA OOM, the job stops with logs.

Benchmark updates are discarded. Main training starts again from the released
base, so its example budget remains exactly 50,000. Selection never uses accuracy.
`requested_config.json`, `config.json`, and `benchmark/summary.json` distinguish
the requested and actual batch. `vram_rank_0.jsonl`, `vram_rank_1.jsonl`, and
`throughput.jsonl` describe the main run. UUIDs passed to `nvidia-smi` include the
required `GPU-` prefix, fixing the optional utilization query in the original
runner. GPU visibility assigned by Slurm is never changed.

Only LoRA adapters are updated. CPU DDP verification checks unchanged frozen
base weights, identical adapter updates across ranks, exact sample counts,
adapter save/reload, bitwise-identical resumed training, and merged scoring.
The GPU job repeats update/replica checks with the actual model and CUDA.
Checkpoints include adapter weights, optimizer, scheduler and both rank RNG
states; the final evaluation reloads the pinned base plus saved adapters.
The final adapter checkpoint, metrics and raw predictions are retained.

Launch from `tinygsm_finetune/` with a fresh run directory:

```bash
sbatch experiments/two_gpu_lora/verify.sbatch runs/NEW_RUN/verification
# After the check passes:
sbatch experiments/two_gpu_lora/train.sbatch \
  runs/NEW_RUN experiments/two_gpu_lora/config.json runs/NEW_RUN/verification/passed.json
```
