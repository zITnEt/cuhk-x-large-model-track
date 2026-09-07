# CUHK-X Large Model Track

Local, reproducible workspace for the [Kaggle competition](https://www.kaggle.com/competitions/cuhk-x-competition-large-model-track).

**Current experiment (format 31):** ten separate memories retrieved through four
backbone-specific cross-attention modules per decoder block (eight modules total),
a training-only pairwise ordering loss added to CTC, and a larger multi-cardinality
MLP. See [the controlled configuration-27 experiment](docs/shared-retrieval-pairwise-multi-mlp.md).

**Preceding architecture (format 30):** ten independent cross-attention branches at
native window counts (four IV2 × 64, four V-JEPA2 × 32, IMU × 64, skeleton × 64),
then four visual-pair fusions and six-modality fusion. Sensor temporal Transformers
are removed. IMU uses a new cache with magnetic, Euler, quaternion, temperature and
height inputs. See [the current architecture and training commands](docs/hierarchical-attention.md).
Older architecture descriptions below document preceding experiments.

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

Original LIMU-BERT inference code and four pretrained encoder checkpoints can be
installed with `.\scripts\setup_limu_bert.ps1` and checked with
`.\.venv\Scripts\python.exe -m cuhkx.limu_bert`. The Kaggle notebook uses the same
offline bundle. See [setup and input requirements](docs/limu-bert-setup.md).
This does not replace the current handcrafted IMU features or start training.

The visual temporal encoder uses the official UniVTG CLIP-B/32 checkpoint pretrained on
4M temporal annotations. Install and SHA-256 verify it once with:

```powershell
.\.venv\Scripts\python.exe scripts\setup_univtg.py
```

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
encoded independently with the frozen video backbone and cached once per sampling density. All
answer categories then reuse frozen UniVTG visual temporal features and jointly train the sensor
temporal encoders plus one shared query decoder;
only their final task-specific scoring layers differ. Models are selected with one
subject-disjoint validation split by default:

```powershell
# All categories use 64 windows per visual modality.
.\.venv\Scripts\python.exe -m cuhkx.stage2 features --split train
.\.venv\Scripts\python.exe -m cuhkx.stage2 features --split test

# Uniformly sample 50 hyperparameter points, train every point for all 200 epochs,
# and retain the point with the best subject-disjoint validation accuracy.
.\.venv\Scripts\python.exe -m cuhkx.stage2 train-head `
  --features artifacts\features\stage2_train.npz

# Decode every category and create a validated submission.
.\.venv\Scripts\python.exe -m cuhkx.stage2 predict `
  --features artifacts\features\stage2_test.npz `
  --head artifacts\models\stage2_heads.pt `
  --output artifacts\submissions\stage2.csv
```

Every `train-head` run writes two review artifacts beside its checkpoint: a
`*.predictions.jsonl` ledger and `*.predictions.metadata.json`. The ledger is
evaluation-mode output (dropout disabled) for both each fold's training rows
and held-out validation rows. Each record includes question/recording/subject
metadata, answer probabilities and available modalities; multi rows also carry
option, cardinality and set probabilities, while sequence rows carry window
action/blank probabilities and all 24 permutation scores. For cross-validation,
filter `split == "validation"` to obtain one out-of-fold prediction per question.

Depth, Depth_Color, IR, and Thermal now share the frozen official UniVTG video path: normalized
start/end time features are appended to each 512-D window, the checkpoint's 514-to-512-to-512
projector and video token embedding are applied, and its four-layer 512-wide, eight-head temporal
Transformer contextualizes each modality independently. Four trainable LayerNorm + 512-to-256
output adapters handle modality-specific statistics. IMU and skeleton retain their own trainable
single-layer temporal Transformers, with no temporal weights shared with video or with each other.
Encoded streams retain their original modality order and availability masks. One
shared two-layer query decoder applies answer-query self-attention and full-timeline cross-attention
to the concatenated memory for every category. UniVTG is always kept in evaluation mode and excluded
from gradients, optimizer groups, and per-fold head state dictionaries. The external checkpoint is
strictly checked by size, SHA-256, configuration, tensor count, and PyTorch key/shape loading.
`single`, `emotion`, `combination`, and `object_interaction` retain category-specific scalar output
scorers. `multi` runs the four individual options through the same shared query decoder, scores each option
independently with a residual FFN using GELU and SiLU activations, and predicts cardinality from a
permutation-invariant mean/max summary of visual
updates and unsorted option logits. Cardinality gradients flow through the option scorer so the
entire head is trained jointly with the normalized likelihood of all 15 non-empty sets. Inference
returns the highest-probability set from that complete distribution. `sequence` retains the
complete 64-by-4 window/action score matrix from full-timeline action self-attention and
cross-attention. A differentiable one-sided Drop-DTW program scores every action order while
requiring all four actions, allowing actions to span multiple windows, and dropping interspersed
video windows as background. Following the paper, training minimizes the Drop-DTW alignment cost
for the labeled action order (`L_dtw`) plus its visual/action clustering regularizer (`L_clust`),
without reversed-timeline augmentation. The clustering term attention-pools one visual vector per
action and drives the resulting visual/action correspondence matrix toward the identity. Inference
evaluates Drop-DTW for all 24 orders and returns the lowest-cost order.
Head checkpoint format 29 replaces the static V-JEPA scale with a question/category-conditioned,
availability-aware convex gate. InternVideo2 retains all 64 windows, V-JEPA is linearly aligned from
32 to 64 windows, and the sequence decoder uses a two-layer dilated temporal residual convolution
before Drop-DTW or CTC scoring. Cached feature archives remain compatible, but older heads must be
retrained; weights are not silently migrated.
The sensor training script uses format-versioned checkpoint paths to preserve previous runs.
The Kaggle notebook imports the same uploaded source and verifies encoder independence before
training. See [the Kaggle workflow](kaggle/README.md).

The opt-in motion-context IMU cache now keeps the frozen 72-dimensional LIMU-BERT acceleration/
gyro embedding for each wearable and adds exactly 12 values: magnetometer XYZ, three unwrapped Euler
coordinates, normalized sign-continuous quaternion Q0-Q3, height, and pressure. A zero-initialized
Linear(12,72) residual injects those values before the existing 72-to-128-to-256 device projection
and query/quality-aware five-device fusion. Temperature and battery are deliberately excluded. This
encoder has a new contract ID and requires new train/test feature archives and a freshly trained head;
magnetic-only submitted checkpoints continue to load against their original caches.

Missing streams are zeroed after temporal encoding and masked from query cross-attention.
Stage 3 remains available through
`scripts\setup_stage3.ps1` as an optional
zero-shot comparison or ensemble member; it is no longer installed by the default setup.

### Radar fusion pilot

Radar is available as an opt-in seventh stream after Depth, Depth_Color, IR, Thermal, IMU,
and Skeleton. The cache builder groups the point detections on the clip timeline, builds 64
overlapping local descriptors from XYZ, Doppler velocity, SNR, noise, point coverage, and frame
coverage, and stores both a bounded quality value and an explicit per-window validity mask. SNR
and noise are retained separately; no undocumented SNR/noise ratio is assumed. Missing windows
remain exactly zero and cannot enter radar self-attention or answer-query cross-attention.

Append Radar to an existing six-stream cache without recomputing IMU or Skeleton:

```powershell
.\.venv\Scripts\python.exe -m cuhkx.sensors `
  artifacts\features\stage2_train_64w_imu_skeleton.npz `
  --output artifacts\features\stage2_train_64w_imu_skeleton_radar.npz `
  --radar
```

The same command also accepts a four-stream visual cache, in which case it appends all three
sensors. Train a fresh head against the seven-stream archive; six-stream archives and their
checkpoints continue to load unchanged. The pilot encoder is deliberately identified as
`radar-point-window-v1` rather than presented as pretrained. Its versioned `[T, 512]` contract,
packed prefix, temporal mask, and independent radar projection/Transformer are also used by the
pretrained path.

For the pretrained experiment, pin the
[official Wave2Body source](https://github.com/Galaxywalk/Wave2Body), download the official
[`wave2body_workspace_artifacts_20260718.tar.zst` checkpoint bundle](https://drive.google.com/drive/folders/1NI9k3TRUbfI9hZjrcJvyKnCfaNIVOYBT),
and point the cache builder at
either a released mmWave-tokenizer checkpoint or a released HPE checkpoint containing
`mmwave_tokenizer_state_dict`:

```powershell
.\scripts\setup_wave2body.ps1

.\.venv\Scripts\python.exe -m cuhkx.sensors `
  artifacts\features\stage2_train_64w_imu_skeleton.npz `
  --output artifacts\features\stage2_train_64w_imu_skeleton_wave2body.npz `
  --wave2body-checkpoint D:\models\wave2body\best.pth `
  --radar-device cuda
```

This backend loads the official Point-MAE tokenizer strictly, freezes it, forms its 96 FPS/32-NN
patches for every radar window, support-weighted-pools the 96 pretrained 128-D tokens, and packs the
result beside the same quality sidecar. The archive records SHA-256 hashes for both the checkpoint
and upstream tokenizer implementation, plus the exact channel mapping and scales. CUHK-X has XYZ,
Doppler, SNR, and noise rather than Wave2Body's native sensor intensity contract, so the default
transfer maps `XYZ + SNR` for four-channel checkpoints and `XYZ + SNR + Doppler` for five-channel
checkpoints. Treat the configurable intensity/velocity scales as validation-selected domain-adapter
hyperparameters; do not tune them on test labels.

The text side ensembles category-aware statements with the complete question and candidate answer.
Keep model revisions, settings, modality weights, and validation scores in `artifacts/logs` so a
top solution can be reproduced during organizer verification.

### Emotion action-change auxiliary loss

An opt-in emotion experiment adds a training-only scalar regression scorer while
retaining the existing emotion cross-entropy and inference path. It derives
targets from frozen action/manner text embeddings using only eligible training
recordings. Existing video/sensor feature caches are reused.

See [the action-change training guide](docs/action-change-training.md) for target
cache preparation, CE/fixed-target/text-target comparisons, and resumable training.
The default is fresh head training; existing selected checkpoints are not replaced.

### Pretrained skeleton experiment

An optional frozen ST-GCN++ encoder replaces only the skeleton feature stream,
using explicit H36M17-to-NTU25 mapping and overlapping timestamped motion windows.
It preserves existing archives and rejects mismatched QA checkpoints. See the
[ST-GCN++ setup and experiment guide](docs/stgcnpp-skeleton.md) for extraction,
the paired pilot, input-adaptation assumptions and verification limits.
