# TinyGSM fine-tuning of a pretrained masked diffusion model

This folder fine-tunes the released Qwen2.5-Coder-0.5B masked diffusion model (MDLM) on TinyGSM and scores it on
the GSM8K test set, where the model answers each question with a Python function. It compares four ways of
building training states at a matched number of updates:

| Arm | Training states |
|---|---|
| `mdlm` | Ordinary MDLM: fresh rows and independent random masks every update |
| `puma` | PUMA: confidence-ordered progressive unmasking in 12 stages, collapse at confidence 0.9 |
| `e_s4` | E: confidence-ordered unmasking on the fixed schedule 512, 384, 256, 128 masked of 512, no collapse |
| `e_s8` | E with 8 states: 512, 448, 384, 320, 256, 192, 128, 64 |

Each arm was trained with seeds 2026, 2027 and 2028 (18,000 updates, effective batch 256, 2 A100-40GB GPUs, about
20 hours per run). GSM8K scores of all twelve runs at every evaluation step are in `results/gsm8k_curves.csv`.

## Layout

- `experiments/mdlm_puma_e/`: the three-seed experiment above (see its README).
  - `train.py`: training and evaluation entry point.
  - `puma_adapter.py`, `progressive_reference.py`: PUMA and E state construction.
  - `evaluation.py`, `validation.py`: GSM8K and TinyGSM holdout evaluation.
  - `verify.py`: checks of the state construction and of resuming.
  - `three_seed_report.py`: result tables, tests and figures.
- `experiments/mdlm_puma_pair/`: the earlier matched MDLM/PUMA pair. Its `prepare.py` builds the training data used
  by `mdlm_puma_e`.
- `experiments/two_gpu`, `two_gpu_lora`, `puma_finetune`: earlier pilots (full and LoRA fine-tuning, first PUMA
  integration).
- `scripts/`: model and GSM8K download, base-model GSM8K evaluation, the 50k pilot data split and shared MDLM
  helpers.
- `configs/`: evaluation and pilot configs. `configs/mdlm_puma_e/` holds the twelve run configs, the batch plan and
  the smoke-test configs.
- `vendor/`: code reused from other projects (see below).
- `tests/`: unit tests for the evaluation protocol and training helpers.

## Required packages

Python 3.11 and a CUDA 12.9 build of PyTorch. `requirements-train.txt` pins:

- torch 2.13.0+cu129
- transformers 4.57.1, tokenizers 0.22.1, huggingface-hub 0.36.0, safetensors 0.8.0
- accelerate 1.11.0, peft 0.17.1, datasets 4.2.0, torchmetrics 1.8.2
- numpy 2.3.5

`three_seed_report.py` also needs scipy and matplotlib, and importing the repository's `data` package needs omegaconf. One environment serves every script here:

```bash
cd tinygsm_finetune
python3.11 -m venv .train_venv
.train_venv/bin/pip install -r requirements-train.txt --extra-index-url https://download.pytorch.org/whl/cu129
.train_venv/bin/pip install scipy matplotlib omegaconf==2.4.0
ln -s .train_venv .venv        # scripts/prepare.sbatch uses .venv
```

## Data and model

No datasets or model weights are stored in the repository.

- **Base model:** [`dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-mdlm-v0.1`](https://huggingface.co/dllm-hub/Qwen2.5-Coder-0.5B-Instruct-diffusion-mdlm-v0.1)
  at revision `a284e895a6248256baf2f60502e54aba61b24c1a`.
- **GSM8K test set:** [OpenAI grade-school-math](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl)
  at commit `3101c7d5072418e28b9008a6636bde82a006892c` (1,319 questions). The preparation also checks every question
  against the PUMA authors' GSM8K cache, `data/gsm8k_test/test_mdm.json` in the repository root.
- **TinyGSM:** [`TinyGSM/TinyGSM`](https://huggingface.co/datasets/TinyGSM/TinyGSM) at revision
  `5049a7840fa546985eaae4c698d5daf6fdf7b47d`. We pretokenize 1,000,000 rows with the repository's
  `data/tiny_gsm.py`, then draw 800,000 training rows and a 256-row holdout from them.

### 1. Pretokenize TinyGSM

From the repository root, with the environment above:

```bash
tinygsm_finetune/.train_venv/bin/python -c "from data.tiny_gsm import pretokenize_tinygsm; pretokenize_tinygsm('data/tiny_gsm_pilot', limit=1_000_000, shuffle_seed=2026, revision='5049a7840fa546985eaae4c698d5daf6fdf7b47d', tokenizer_revision='91d2aff3f957f99e4c74c962f2f408dcc88a18d8')"
```

The preparation expects two more files next to the cache: `source.json` (the cache metadata with the sha256 of its
three files) and the tokenizer in `tokenizer/`:

```bash
cd data/tiny_gsm_pilot
../../tinygsm_finetune/.train_venv/bin/python - <<'EOF'
import hashlib, json
from transformers import AutoTokenizer

def sha256(name):
    digest = hashlib.sha256()
    with open(name, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()

meta = json.load(open("meta.json"))
meta["sha256"] = {name: sha256(name) for name in ("labels.bin", "prompt_mask.bin", "meta.json")}
json.dump(meta, open("source.json", "w"), indent=2)
AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B", revision="91d2aff3f957f99e4c74c962f2f408dcc88a18d8").save_pretrained("tokenizer")
EOF
```

### 2. Point the configs at the data

Four config fields name data folders on our cluster. With the layout above, relative to `tinygsm_finetune/`:

| File | Field | Value |
|---|---|---|
| `configs/qwen_coder_gsm8k.json` | `legacy_test_cache` | `../data/gsm8k_test/test_mdm.json` |
| `configs/qwen_coder_gsm8k.json` | `legacy_tokenizer` | `../data/tiny_gsm_pilot/tokenizer` |
| `configs/tinygsm_mdlm_pilot.json` and `experiments/mdlm_puma_pair/prepare_config.json` | `source_directory` | `../data/tiny_gsm_pilot` |
| the same two files | `source_tokenizer` | `../data/tiny_gsm_pilot/tokenizer/tokenizer.json` |

### 3. Prepare the model and data

All jobs run from `tinygsm_finetune/` on a Slurm cluster:

```bash
sbatch scripts/prepare.sbatch                    # download the model and GSM8K, run the unit tests
sbatch scripts/prepare_mdlm.sbatch               # 50k pilot split, which the 800k set extends
sbatch experiments/mdlm_puma_e/prepare.sbatch    # 800k training rows and the 256-row holdout
```

## Running the experiment

```bash
mkdir -p runs/mdlm_puma_e_20261115/smoke
cp configs/mdlm_puma_e/*.json runs/mdlm_puma_e_20261115/
cp configs/mdlm_puma_e/smoke/*.json runs/mdlm_puma_e_20261115/smoke/
sbatch experiments/mdlm_puma_e/verify.sbatch runs/mdlm_puma_e_20261115/verification
sbatch experiments/mdlm_puma_e/smoke.sbatch runs/mdlm_puma_e_20261115
```

Then one job per run, here PUMA with seed 2027:

```bash
sbatch experiments/mdlm_puma_e/train.sbatch runs/mdlm_puma_e_20261115/puma_seed2027 \
  runs/mdlm_puma_e_20261115/puma_seed2027_config.json \
  runs/mdlm_puma_e_20261115/verification/passed.json \
  runs/mdlm_puma_e_20261115/benchmark_plan_reused.json
```

The config names are `<arm>_config.json` for seed 2026 and `<arm>_seed2027_config.json` or
`<arm>_seed2028_config.json` for the other seeds. A run stopped by its wall-time reserve resumes from its newest
checkpoint when `resume` is added as a fifth argument. After all twelve runs:

```bash
.train_venv/bin/python experiments/mdlm_puma_e/three_seed_report.py runs/mdlm_puma_e_20261115
```

### Cluster-specific settings

The scripts were written for our cluster. Before running them elsewhere, change:

- the `#SBATCH` headers (partition, account, QoS, `--chdir`, log folder and excluded nodes),
- the conda Python that `scripts/prepare.sbatch` and `scripts/setup_mdlm_train.sbatch` build their environments
  from (not needed if you created the environment as above),
- the `cd` in `experiments/mdlm_puma_e/queue_watcher.sh`, an optional automatic submitter.

## Reused code

- **PUMA:** this repository is a fork of the PUMA authors' code
  ([JaeyeonKim01/PUMA](https://github.com/JaeyeonKim01/PUMA)). The `progressive_reference.py` files in
  `experiments/mdlm_puma_e`, `mdlm_puma_pair` and `puma_finetune` are adapted from its `progressive.py`. The
  `mdlm_reference.py` files copy the `mdm_loss` function of its `train.py`. `vendor/puma_scoring.py` copies the
  GSM8K scoring functions of its `eval/gsm8k_eval.py`. Provenance and hashes are in each experiment's
  `ORIGIN.json` and in `vendor/scorer_origin.json`.
- **dLLM:** `vendor/mdlm_reference/` holds unchanged copies of the MDLM trainer, schedulers and data utilities of
  [ZHZisZZ/dllm](https://github.com/ZHZisZZ/dllm) at commit `ca176752`, with its Apache-2.0 license. File hashes
  are in `vendor/mdlm_reference/ORIGIN.json`.
- **Qwen MDLM checkpoint:** `vendor/qwen_reference_sampling.py` and `vendor/qwen_model_card.md` come from the base
  model's model card (`vendor/qwen_reference_origin.json`).
