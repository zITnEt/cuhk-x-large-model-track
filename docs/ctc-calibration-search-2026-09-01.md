# CTC + multi calibration: distributed search

Experiment `4d65da06f7a783be`, requested on 2026-09-01.

Implementation and verification are complete. Laptop training started at 00:41
Asia/Tashkent on the RTX 4060. Its original 25 trials completed; trial 18 leads at
62.3042% overall validation accuracy (59.4219% macro). The laptop resumed at trial
26 after reallocation. Full-data epochs take roughly 3.3–3.6 seconds and about 4 GB
GPU memory. Private Kaggle notebook version 3 is running trials 38–50.

## Fixed protocol

- One manifest with 50 distinct random hyperparameter points, seed 42.
- Laptop completed trials 1–25. Per the user's revised equal-remaining-load
  instruction, laptop also gets trials 26–37 and Kaggle gets trials 38–50.
  At reallocation time this was 12 versus 13 remaining trials.
- Every trial executes 100 epochs, with no early stopping. Rank its best validation
  checkpoint by overall exact accuracy, then macro accuracy, then lower trial ID.
- Only active CTC parameters are sampled: classification/shared learning rate,
  multi learning rate, sequence learning rate (all uniform [0.0001, 0.003]), and
  weight decay (uniform [0, 0.01]). DropDTW settings are not sampled.
- Select across **all 50 completed trials**. Freshly initialize and train the
  winning hyperparameter configuration for **200 total epochs**. This is not an
  additional 200 epochs on top of the search checkpoint.
- Fit the two multi temperatures once after final uncalibrated checkpoint
  selection, then generate, validate and submit the 682 test answers once.
- Both workers use batch size 32, full precision, TF32 disabled, the same frozen
  features and byte-verified source. Different GPUs/Torch versions need not be
  bitwise identical.
- Current shared architecture defaults are retained: one temporal layer per
  modality group, shared candidate decoder, LIMU nine-axis and handcrafted pose
  cached features. This differs from the historical three-layer winner.

Validation stays at user20, user4, user8 and user9 (894 questions). User1 and user2
are reserved for calibration (392 questions, of which 76 are multi). All their
questions are excluded from gradient training and checkpoint/hyperparameter
selection. Weight fitting uses the remaining 2,801 questions from 12 subjects.
Validation is a selection set, not an unbiased final test set.

## Paths and commands

Run root: `artifacts/models/ctc_calibration_search_20260901`.

- `limu9_experiment.json`: all trial points, partitions and source/feature hashes.
- `runtime/project`: immutable source extracted from the same archive sent to Kaggle.
- `laptop/search_progress.json`: current trial/epoch and validation accuracy.
- `laptop-process.json`, `laptop.stdout.log`, `laptop.stderr.log`: local process and logs.
- `laptop/search_resume.pt`: model, optimizer and RNG state saved each epoch.
- `kaggle/`: imported remote checkpoints after the notebook session completes.
- `final/`: global ranking, 200-epoch result, calibration and submission receipt.

Start/resume the laptop worker without duplicating a live process:

```powershell
.\scripts\start_ctc_search.ps1
```

The laptop must stay powered and awake. No power settings were changed.

## Kaggle approval and launch

Staging directory: `artifacts/kaggle-ctc-calibration-training`.
Notebook directory: `kaggle/ctc-calibration-training`.

The 1,162,979,194-byte package contains derived training embeddings and labels,
project Python source, manifests, and public original LIMU-BERT weights. It contains
no raw recordings, credentials, or test answers. Intended destination is the existing
**private** dataset `zafarnematov/cuhkx-limu9-training-assets`; the notebook is
`zafarnematov/cuhkx-limu9-distributed-search`. The new private version is ready.

Automatic security review initially rejected the upload because general authorization
to train on Kaggle was insufficiently specific. The user then explicitly approved
the export. The private dataset version became ready, and notebook version 3 launched
successfully. Its verified manifest contains exactly trials 38–50.

Preserve the published feature/source hashes and notebook manifest hashes. Do not
regenerate from later-edited live source. Check remote status before a push or retry.

```powershell
.venv\Scripts\kaggle.exe datasets version -p artifacts\kaggle-ctc-calibration-training `
  -m "CTC calibration search: Kaggle trials 38-50" -r skip --quiet
.venv\Scripts\kaggle.exe datasets status zafarnematov/cuhkx-limu9-training-assets
.venv\Scripts\kaggle.exe kernels push -p kaggle/ctc-calibration-training --accelerator NvidiaTeslaT4
```

Kaggle pauses cleanly at eight hours. After a completed/failed session, download
and validate its outputs using the **frozen** source runtime:

```powershell
$env:PYTHONPATH = (Resolve-Path artifacts/models/ctc_calibration_search_20260901/runtime/project/src).Path
.venv\Scripts\python.exe scripts/sync_limu_kaggle.py `
  --run-root artifacts/models/ctc_calibration_search_20260901 `
  --staging artifacts/kaggle-ctc-calibration-training --stage-resume
```

Do not collect or overwrite a running/queued notebook. If incomplete, publish its
verified resume payload to the same private dataset and resume after checking no
remote worker is active. The user has approved this private export.

## Finalize and submit

Only after all 50 trial checkpoints validate:

```powershell
.\scripts\start_ctc_search.ps1 -Finalize
```

The finalizer refuses missing/duplicate/mismatched trials. It runs the fresh
200-epoch final training, fits calibration, validates the submission, and uploads
once to `cuhk-x-competition-large-model-track`. Its submission marker is
`CTC-CAL-4d65da06f7a783be`. A receipt prevents duplicate submissions; an ambiguous
upload writes an intent file and requires inspecting submission history before retry.
The user has already requested the eventual competition submission.
