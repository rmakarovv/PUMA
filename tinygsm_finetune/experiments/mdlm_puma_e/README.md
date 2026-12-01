# MDLM, PUMA and E fine-tuning on TinyGSM

Full fine-tuning of the released Qwen2.5-Coder-0.5B MDLM with four ways of building training states, each run
with seeds 2026, 2027 and 2028 on 2 A100-40GB GPUs. This carries the best Sudoku conditions of the repository's
`sudoku_*` experiments over to TinyGSM, starting from a pretrained model because training from scratch was out of
reach on our GPUs.

| Arm | Algorithm | Training states |
|---|---|---|
| `mdlm` | Ordinary MDLM (Sudoku condition A) | Fresh rows and independent random masks every update |
| `puma` | PUMA | Confidence progression, 12 stages (K = 42 at 512), collapse at 0.9 |
| `e_s4` | E | Confidence progression on a fixed schedule of 512, 384, 256, 128 masked of 512, no collapse, random ties |
| `e_s8` | E with more states | Same, schedule 512, 448, 384, 320, 256, 192, 128, 64 |

Mask counts are out of `reference_length` 512 and rescaled to each sequence's answer region (answer plus
supervised terminal padding), so E visits 100, 75, 50 and 25% of that region masked (or eighths for `e_s8`).
These mirror the Sudoku s4 and s8 schedules.

Everything else matches the earlier MDLM/PUMA pair in `../mdlm_puma_pair`: the same 800,000 training rows and
256-row validation split, effective batch 256 (16 per GPU × 2 GPUs × 8 accumulation), 18,000 updates, AdamW at
learning rate 2e-5 with 900 warmup steps and cosine decay, FP32 master weights with BF16 compute, no EMA, the same
loss normalization, and the full GSM8K test set (1,319 questions, 512 total positions, greedy two-token reveals)
plus TinyGSM validation at step 0, every 2,000 updates and at the end.

## Code changes from `mdlm_puma_pair`

- `progressive_reference.py`: optional `mask_schedule` (fixed states as degenerate stage intervals) and
  `random_tie_break`, ported from the repository's `progressive.py`. Both default to off. `ORIGIN.json` records
  the old and new hashes.
- `puma_adapter.py`: an `e` algorithm that passes those options, rejects collapse and K schedules for E, and
  saves and checks both options on resume.
- `train.py`, `train.sbatch`: accept `e`, log E's stage count, copy this folder's source into each run, support
  `--resume` from the newest checkpoint, and exclude cluster nodes whose GPUs failed to initialize.
- `verify.py`: also checks that the PUMA trajectory matches the unextended reference exactly, that E visits
  exactly its scheduled states, reveals in confidence order and never collapses, that invalid E settings are
  rejected, and that E resumes bitwise identically.
- `smoke.sbatch`: 8-update GPU smoke test of both E schedules at the planned microbatch (configs in
  `../../configs/mdlm_puma_e/smoke/`).
- `queue_watcher.sh`: an optional Slurm-cron submitter that queues the arms listed in `<run root>/queue/jobs.txt`
  under a job limit.
- `three_seed_report.py`: result tables, paired tests and figures over all twelve runs.

The batch plan (`../../configs/mdlm_puma_e/benchmark_plan_reused.json`) is reused from the pair, since E runs the
same forward and backward pass per update as PUMA. Microbatch 32 ran out of memory there.

## Running

See `../../README.md` for the environment, data and model setup. Then, from `tinygsm_finetune/`:

```bash
mkdir -p runs/mdlm_puma_e_20261115/smoke
cp configs/mdlm_puma_e/*.json runs/mdlm_puma_e_20261115/
cp configs/mdlm_puma_e/smoke/*.json runs/mdlm_puma_e_20261115/smoke/
sbatch experiments/mdlm_puma_e/verify.sbatch runs/mdlm_puma_e_20261115/verification
sbatch experiments/mdlm_puma_e/smoke.sbatch runs/mdlm_puma_e_20261115
sbatch experiments/mdlm_puma_e/train.sbatch runs/mdlm_puma_e_20261115/<arm> \
  runs/mdlm_puma_e_20261115/<arm>_config.json runs/mdlm_puma_e_20261115/verification/passed.json \
  runs/mdlm_puma_e_20261115/benchmark_plan_reused.json
```
