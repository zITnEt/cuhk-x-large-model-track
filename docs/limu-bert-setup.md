# Original LIMU-BERT installation

For the implemented nine-channel IMU front end, magnetic residual, exact
72–128–256 projection, and distributed training search, see
[the current integration guide](limu9-distributed-search.md). The original
pretrained core described here remains six-channel and unchanged.

For the current pretrained `base_v1` implementation with magnetic, orientation
and all remaining numeric IMU fields, see [the full IMU guide](limu-full-imu.md).
It uses the installed checkpoint and needs no native nine-channel weights.

The inference installation uses the original SenSys 2021 LIMU-BERT, not
LIMU-BERT-X or RAVEN. It is pinned to official repository revision
`decffee7ecb4e2e5d7244b1a759cb80b752dc6c2`:
<https://github.com/dapowan/LIMU-BERT-Public>.

## Laptop

Installed under `third_party/limu_bert_original/` in the project. The four
official pretrained encoder checkpoints are included: `uci`, `hhar`, `motion`
(MotionSense), and `shoaib`. UCI is the loader default for a reproducible first
trial, not a claim that it is best on CUHK-X. No training datasets or GRU
classification checkpoints are downloaded.

```powershell
# Install or repair without downgrading the existing CUDA-enabled PyTorch:
.\scripts\setup_limu_bert.ps1

# Verify all four checkpoints on CPU and on CUDA when available:
.\.venv\Scripts\python.exe -m cuhkx.limu_bert --output artifacts/model_probe/limu_bert_local.json
```

The optional dependency group is `limu`; include it in future `uv sync` commands,
alongside any other extras you use (for example `--extra dev --extra stage2
--extra limu`). The installer adds only the missing inference dependency SciPy
and preserves the existing Torch installation. Do not run upstream's legacy
`requirements.txt` in this environment.

## Python use in the local project

```python
import torch
from cuhkx.limu_bert import load_encoder

device = "cuda" if torch.cuda.is_available() else "cpu"
encoder = load_encoder("uci", device=device)

# Synthetic normalized input for a shape check only, not a real data adapter.
windows = torch.zeros(5, 120, 6, device=device)
windows[:, :, 2] = 1.0
with torch.inference_mode():
    features = encoder(windows)
print(features.shape)  # torch.Size([5, 120, 72])
```

The returned module is the original Transformer, in evaluation mode with frozen
parameters. Its 51,552 parameters are loaded through the full original model
with `strict=True` and `torch.load(weights_only=True)` before discarding the
reconstruction head. Loading checks file hashes. The encoder is not a language
model and does not output activity names or answers.

The installer preserves the original architecture and weights. It changes only
two imports (`models -> .utils`, `utils -> .config`) to prevent generic module
names colliding with InternVideo2. Upstream MIT license, source revision, Git
blob hashes, and installed SHA-256 hashes are preserved in the installed bundle.

## Kaggle, including internet-disabled runs

The standalone installation uses a private dataset containing **only** the
public upstream code, four official checkpoints, MIT license, and hash manifest:

- Dataset: <https://www.kaggle.com/datasets/zafarnematov/original-limu-bert-encoders>
- Verification notebook: <https://www.kaggle.com/code/zafarnematov/cuhk-x-original-limu-bert-setup>
- Local notebook: `kaggle/limu-bert-setup/limu-bert-setup.ipynb`.

The notebook copies Kaggle's unpacked package (or extracts an intact archive) to
`/kaggle/working/original-limu-bert/limu_bert_original`, checks the pinned manifest
and all file hashes, and runs strict checkpoint loading and synthetic inference.
It uses Kaggle's existing Torch/SciPy and needs no internet. The result is saved
as `/kaggle/working/limu_bert_verification.json`. No training runs or competition
data are part of this installation.

The saved verification configuration uses CPU to avoid waiting for a GPU worker.
Enabling a GPU in notebook settings automatically activates CUDA inference and
the CPU/CUDA numerical comparison; no encoder-code change is needed.

Verified on 2026-08-30: Kaggle notebook version 3 completed with Torch
`2.10.0+cpu`. All four checkpoints passed hash verification, strict loading, and
synthetic inference with output shape `[2, 120, 72]`. The notebook is private,
internet is disabled, and its only input is the public-model dataset above.
The downloaded report is
`artifacts/model_probe/limu-kaggle-output/limu_bert_verification.json`; publication
checks are recorded in `artifacts/model_probe/limu-kaggle-publication.json`.
Laptop CPU and RTX 4060 Laptop GPU verification passed separately. Remote GPU
execution has not been verified.

Run `python scripts/prepare_limu_kaggle.py` to regenerate the small upload bundle
and matching notebook. The archive checksum is embedded in the notebook, so
republish both together if you regenerate them. The standalone notebook imports
`limu_bert_original` directly and does not install the broader `cuhkx` project.
For another Kaggle notebook, attach this dataset as input and reuse its extraction
and encoder-loading cell.

## Optional Stage 2 notebook integration (not published by this installation)

The existing `kaggle/stage2-head-training.ipynb` expects this same installation
inside `cuhkx_project.tar.gz`, at `third_party/limu_bert_original/`. Standard Kaggle
PyTorch and SciPy packages are used; the notebook does not downgrade Torch or
fetch weights from the internet. Every fresh session extracts the bundle and
checks all four checkpoints, writing `/kaggle/working/limu_bert_verification.json`.

```powershell
# Prepare the actual source/weights archive plus the existing feature cache:
.\scripts\publish_kaggle.ps1 -StageOnly

# Publish to the existing private dataset/notebook when Kaggle access permits:
.\scripts\publish_kaggle.ps1 -VersionMessage "Install original LIMU-BERT and four encoder checkpoints"
```

Staged upload files are under `artifacts/kaggle-upload/`. They contain the source
archive, existing derived training features, and dataset metadata. They exclude
credentials, raw competition media, test answers, and submissions. The upload
remains private. `RUN_TRAINING = False` remains the notebook default.

This prepares the existing Kaggle workflow; a local notebook test is not evidence
of successful remote publication. Check the actual Kaggle run and its output
report before claiming remote GPU verification.

The Stage 2 publishing route also uploads the roughly 1 GB derived competition
feature cache. Automatic review blocked that broader upload because the request
authorized installing LIMU-BERT, not exporting competition features. Do not use
that route without explicit authorization for the feature upload. The standalone
installation above avoids that payload entirely.

## Input contract and what has not changed

- Input is float32 `[batch, time, 6]`, with acceleration XYZ followed by gyro XYZ.
  The learned positional table supports at most 120 samples. The released
  checkpoints use 20 Hz / 120-sample preprocessing (six-second windows).
- The loader does not normalize units, resample, add missing-data masks, pool
  timestamps, or convert the five-device CSV layout. Check the selected
  checkpoint's physical units and preprocessing before encoding real recordings.
  Original normalization divides acceleration expressed in m/s^2 by 9.8; our
  inspected acceleration is already in g, so do not blindly divide it again.
  Confirm gyro units and mounting conventions as well.
- Our roughly 10 Hz recordings need deliberate rate/window adaptation; doubling
  sample count cannot recover missing high-frequency motion.
- Encode each of the five devices separately using shared weights. Preserve
  device identity and time when fusing features. Quaternions are not part of the
  six pretrained input channels.
- Existing handcrafted 512-dimensional IMU descriptors, feature caches, QA head,
  and training schedule are unchanged. Do not feed those descriptors into this
  six-channel encoder. Raw-window integration and accuracy evaluation are a
  separate next step.
