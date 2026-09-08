# CUHK-X Large Model Track

Local, reproducible workspace for the [Kaggle competition](https://www.kaggle.com/competitions/cuhk-x-competition-large-model-track).

The task is video multiple-choice question answering across HAU (action understanding) and HARn (action reasoning). The metric is exact-match overall accuracy. Multi-answer responses are set-matched; temporal-order responses are order-sensitive.

## Status

- Project: `C:\Users\User\Desktop\cuhk-x-large-model-track`
- Data storage: `D:\datasets\cuhk-x-large-model-track` (linked as `data\`)
- Python: managed 3.12 virtual environment in `.venv\`
- GPU detected during setup: NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM
- Dataset: complete (4,087 train questions, 682 test questions, 13,128 videos)
- Media path coverage: 4,769 / 4,769 question paths resolved
- Extra modalities: 265,337 IMU/radar/skeleton files extracted
- Competition deadline: **September 15, 2026**

## First run

Open PowerShell in this folder:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup.ps1
.\.venv\Scripts\Activate.ps1
cuhkx info
cuhkx baseline
cuhkx validate-submission artifacts\submissions\baseline_semantic_prior.csv
```

To fetch and extract the media from the public Google Drive mirror:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\download_data.ps1 -Source GoogleDrive
```

The Hugging Face mirror is gated. After accepting its access terms and running `hf auth login`, use:

```powershell
.\scripts\download_data.ps1 -Source HuggingFace
```

Downloads are resumable. The script standardizes the layout under `data\raw`, `data\source`, `data\media`, and `data\sensors`.
If Google Drive temporarily quota-limits the large archives, rerun the same command later or accept the gated Hugging Face mirror and switch sources. To fetch only the CSVs, add `-SkipMedia`.

## Useful commands

```powershell
# Dataset inventory and QA distributions
cuhkx info

# Cheap, deterministic sanity-check submission
cuhkx baseline --output artifacts\submissions\baseline_semantic_prior.csv

# Sample eight frames per available modality for one question
cuhkx extract-frames --qa-id test_0001 --frames 8

# Fail fast on wrong IDs, columns, blank answers, or invalid letters
cuhkx validate-submission artifacts\submissions\my_submission.csv

# After accepting Kaggle rules and configuring Kaggle API credentials
.\scripts\submit.ps1 -File artifacts\submissions\my_submission.csv -Message 'experiment name'

# Unit tests and lint
python -m pytest
python -m ruff check .
```

## Repository map

```text
artifacts/               generated frames, logs, and submissions
docs/competition.md      concise task/rules notes
scripts/setup.ps1        creates the Python 3.12 environment
scripts/download_data.ps1 downloads and extracts all competition files
src/cuhkx/               dataset, baseline, frame, and validation code
tests/                   offline unit tests
data/                    junction to D:\datasets\... (ignored by Git)
```

## Important competition constraints

The dataset is non-commercial, restricted to competition/research/education use, and must not be redistributed. Do not commit data, derived annotations that expose it, secrets, or test labels. Competition entry also requires accepting the Kaggle rules and registering on the organizers' official site with a matching team name. See [docs/competition.md](docs/competition.md).

## Next modeling step

InternVideo2 Stage 2 (`OpenGVLab/InternVideo2-Stage2_1B-224p-f4`) is the primary backbone. It scores each answer option against video features without carrying the Stage 3 7B language model. Four-frame local windows are aggregated for ordinary questions and retained as a score timeline for temporal questions.

The checkpoint is gated. Open the [InternVideo2 Stage 2 page](https://huggingface.co/OpenGVLab/InternVideo2-Stage2_1B-224p-f4), request access, and wait for approval. Then run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_stage2.ps1 -DownloadModel

# Check CUDA, the pinned official source, access, and cached weights.
.\.venv\Scripts\python.exe -m cuhkx.stage2 check

# Run one zero-shot video-option inference.
.\.venv\Scripts\python.exe -m cuhkx.stage2 infer --qa-id training_0001
```

The setup script pins the official OpenGVLab code under the ignored `third_party` directory and applies a small Windows compatibility patch that disables unused Linux-only FlashAttention imports. Weights remain in `D:\models\huggingface\hub`.

### Fit Stage 2 to CUHK-X

The GPU-heavy encoder stays frozen. Depth, Depth_Color, IR, and available Thermal streams are
encoded independently with the shared backbone and cached once per sampling density. Small
category-specific similarity adapters and missing-modality fusion gates are then trained with a
subject-disjoint validation split:

```powershell
# All categories use sixteen windows per visual modality.
.\.venv\Scripts\python.exe -m cuhkx.stage2 features --split train
.\.venv\Scripts\python.exe -m cuhkx.stage2 features --split test

# Uniformly sample 50 hyperparameter points, train for up to 200 epochs,
# and retain the point with the best subject-disjoint validation accuracy.
.\.venv\Scripts\python.exe -m cuhkx.stage2 train-head `
  --features artifacts\features\stage2_train.npz

# Decode every category and create a validated submission.
.\.venv\Scripts\python.exe -m cuhkx.stage2 predict `
  --features artifacts\features\stage2_test.npz `
  --head artifacts\models\stage2_heads.pt `
  --output artifacts\submissions\stage2.csv
```

`single`, `emotion`, and `object_interaction` use Gumbel-softmax weights to pool all sixteen
windows for each option;
`combination` uses temporally attended option classification.
`multi` expands A-D into 15 non-empty combined-action text options and applies the same temporal
attention classifier with 15-way cross-entropy. `sequence` retains the complete 16-by-4
window/action score matrix and scores each of the 24 action orders using its best strictly
monotonic timestamp assignment.
Every question category
owns separate modality adapters and fusion gates; missing visual streams receive zero fusion
weight. Stage 3 remains available through
`scripts\setup_stage3.ps1` as an optional
zero-shot comparison or ensemble member; it is no longer installed by the default setup.

The text side ensembles category-aware statements with the complete question and candidate answer.
Keep model revisions, settings, modality weights, and validation scores in `artifacts/logs` so a
top solution can be reproduced during organizer verification.
