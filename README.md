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

The included majority baseline proves the data/submission plumbing. A competitive approach should sample aligned Depth/Depth_Color/IR/Thermal frames, run a strong vision-language model per modality, and ensemble category-aware answers. Keep every prompt, model version, seed, and response in `artifacts/logs` so a top solution can be reproduced during organizer verification.
