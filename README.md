<div align="center">

<img src="figure/puma_title.svg" alt="PUMA: Progressive Unmasking for Accelerated Masked Diffusion Training" width="980" />

</div>

<p align="center">
  <a href="https://arxiv.org/abs/2602.10314">
    <img
      src="https://img.shields.io/badge/Paper-Arxiv-red?logo=arxiv&logoColor=red"
      alt="PUMA Paper on arXiv"
    />
  </a>
</p>

<p align="center">
  <img src="figure/fig_tinygsm_with_arm.svg" alt="PUMA Main Figure" width="700">
</p>

---

## Overview

**PUMA (Progressive Unmasking)** is a simple modification to the forward process of **Masked Diffusion Models (MDMs)**.
Instead of training on randomly masked sequences, PUMA aligns that training- and inference- time masking patterns, thereby focusingon inference-aligned masks and speeding up training. 

---
## About this fork

This repository is our course project's fork of the PUMA authors' code, [JaeyeonKim01/PUMA](https://github.com/JaeyeonKim01/PUMA), which accompanies the paper above. The authors wrote `train.py`, `train_block.py`, `sampling.py`, `progressive.py`, `progressive_block.py`, `model/`, `eval/`, `data/` and the stock configs in `yaml_files/`. We extended `train.py`, `sampling.py`, `progressive.py` and `data/tiny_gsm.py` and added:

- **Sudoku progression conditions** that separate the parts of PUMA (section [Sudoku progression conditions](#sudoku-progression-conditions)), with fp32 cell ranking during decoding, re-evaluation, export and analysis scripts in `scripts/`, and the logs and result tables of all runs in `results/sudoku/`.
- **TinyGSM fine-tuning of a pretrained masked diffusion model** in [`tinygsm_finetune/`](tinygsm_finetune/README.md), which compares MDLM, PUMA and the E conditions on GSM8K. It has its own README, requirements and results.

The authors' repository has no license file, so this fork has none either. Code we copied from other projects is listed in `tinygsm_finetune/README.md`.

**Required packages.** Python 3.11 and the pinned versions in `requirements.txt`: torch 2.13.0 (CUDA 12.9 build), numpy, tqdm, omegaconf, transformers, datasets, wandb, gdown and matplotlib. `bash scripts/setup_env.sh` builds a venv from it. The W&B report scripts (`scripts/*wandb*.py`) also need `wandb-workspaces`. The authors' `environment.yml` (below) runs the original code.

**Data.** No training data or model weights are stored here. The only data file is the authors' GSM8K test cache, `data/gsm8k_test/test_mdm.json`. Sudoku comes from the authors' [Google Drive folder](https://drive.google.com/drive/folders/1VNg6G9faB4FIoFv_9ktspYHURokLKumb?usp=sharing) (`scripts/download_sudoku.sh` fetches it). TinyGSM is [`TinyGSM/TinyGSM`](https://huggingface.co/datasets/TinyGSM/TinyGSM), and the GSM8K test set is from [OpenAI grade-school-math](https://github.com/openai/grade-school-math). `tinygsm_finetune/README.md` lists the exact revisions.

**Cluster settings.** The `scripts/*.sbatch` launchers name our Slurm partition, account and QoS. Change them for another cluster.

---
## Quick Start

### 1. Install Environment

```bash
# Create and activate conda environment
conda env create -f environment.yml
```

The slurm training script (see below) activates the environment automatically. To activate manually, run:

```bash
conda activate puma
```

### 2. Data preparation
We provide PUMA codebases for Sudoku and TinyGSM. 

- Sudoku: Download *sudoku-train-data.npy* and *sudoku-test-data.npy* from [here](https://drive.google.com/drive/folders/1VNg6G9faB4FIoFv_9ktspYHURokLKumb?usp=sharing) and put them in the `data/sudoku_new` folder. 

- TinyGSM: Run `data/tiny_gsm.py` that gives you files `labels.bin`, `meta.json`, and `prompt_mask.bin` for pretraining in the desired `out_dir` directory.

### 3. Run Training
Submit a job using the SLURM script:

```bash
sbatch job.sh
```

The SLURM script calls `train.py`, which handles the training loop.

### 4. Configuration

Config files are located in `yaml_files/`. Edit these YAML files to adjust:
- Model architecture
- Training hyperparameters  
- Dataset settings
- Logging options

We provide one config each for PUMA and the baseline for the following three settings: Sudoku, TinyGSM (standard), TinyGSM (block diffusion).

Please note that you need to update `wandb.entity` in the config, as well user-specific settings such as `account` and `partition` in `job.sh`, before launching a training run.

To train a block diffusion model, run `train_block.py` instead of `train.py`.

For ARM initialization, first pretrain an ARM model by setting `model.causal=true` in the config, and then initialize an MDM by setting `model.arm_init` in the config, and resetting `model.causal` to `false`.

### 5. Monitoring

Training logs and checkpoints are saved according to the paths specified in your config file. The training file also logs results to wandb.

---

## Explanation of each files
- `train.py`: unified file that handles the MDM pretraining (includes the vanilla MDM pretraining). Includes evaluation accuracy logging. This file is used for both Sudoku and TinyGSM, but not block diffusion.
- `train_block.py`: Training file for MDM pretraining in the block diffusion setting.
- `sampling.py`: sampling for a given MDM
- `progressive.py`': PUMA via batch streaming implementation. The implementation detail can be found in Section 3.2 and Appendix B.1.
- `progressive_block.py`: PUMA implementation for block diffusion. 
- `model`: our Qwen2-style attention implementations
- `eval`: eval util functions for Sudoku / TinyGSM

## Sudoku progression conditions
This fork adds Sudoku training conditions that separate the parts of PUMA. All of them use PUMA's Sudoku model and hyperparameters, and each one is a config in `yaml_files/`.

| Code | Config | Training grids |
|---|---|---|
| A | `sudoku_A_random.yaml` | Random masking (standard MDM training) |
| B | `sudoku_B_schedule.yaml` | Fixed 4-stage mask schedule, new puzzle every update |
| D | `sudoku_D_random.yaml` | Same puzzle for 4 stages, revealed cells stay revealed, random reveal order |
| E | `sudoku_E_confidence.yaml` | As D, but the most confident cells are revealed first |
| F | `sudoku_F_gtmargin.yaml` | As D, but cells are ranked by the ground-truth margin |
| P | `sudoku_PUMA_reference.yaml` | PUMA as published |
| PN | `sudoku_PUMA_nocollapse.yaml` | PUMA without confidence fast-forwarding |

The `*5_floor1.yaml` configs add a fifth stage with a single hidden cell.

Setup and training on Slurm, from the repo root:
```bash
BASE_PYTHON=/path/to/python3.11 bash scripts/setup_env.sh
bash scripts/download_sudoku.sh
mkdir -p runs/logs && sbatch scripts/preprocess_sudoku.sbatch
EXP_DIR=runs/sudoku sbatch scripts/run_sudoku_AE.sbatch A:1000 E:1000 F:1000
```
`run_sudoku_AE.sbatch` takes `COND:SEED` items for A, E, F, P and PN. E and F also take states-per-puzzle variants such as `E_s2`, `E_s8` or `F_s4_f1` (2, 4 or 8 states, `_f1` adds a final state with one hidden cell), and `scripts/analyze_sudoku_speed.py` measures the updates needed to reach 50, 75 and 90% accuracy. Condition C (reuse only) was run by a teammate from a frozen copy of the code on the `sudoku-c` branch. Its results are in the CSV files, and its launch package stays on that branch. `scripts/run_sudoku_variant_debug.sbatch` runs one config for one seed per job on the debug queue, and was used for the floor-1 configs. B and D have their own launchers (`scripts/run_sudoku_B.sbatch`, `scripts/run_sudoku_D.sbatch`). `scripts/reeval_sudoku.py` re-scores saved checkpoints with an fp32 decode, and `scripts/export_sudoku_results.py` collects all runs into the CSV files in `results/sudoku/`.

## Citation
If you find this repository helpful, please consider citing our paper:

```bibtex
@misc{
    kim2026stoptrainingworstprogressive,
    title={{S}top {T}raining for the {W}orst: {P}rogressive {U}nmasking {A}ccelerates {M}asked {D}iffusion {T}raining},
    author={Jaeyeon Kim and Jonathan Geuter and David Alvarez-Melis and Sham Kakade and Sitan Chen},
    year={2026},
    eprint={2602.10314},
    archivePrefix={arXiv},
    primaryClass={cs.LG},
    url={https://arxiv.org/abs/2602.10314}, 
}
```
