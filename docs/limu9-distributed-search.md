# Nine-axis LIMU-BERT experiment

Original experiment `f0ed54580a90674b`, created 2026-08-31 (Asia/Tashkent).

## Completed: final training and competition submission

Trial 18 finished all 200 additional epochs on 2026-08-31 at 08:06:19 UTC
(13:06:19 Asia/Tashkent). All 200 epoch records and the final checkpoint were
validated. The best continuation checkpoint was epoch 45, with validation
accuracy **63.98210117397559%**, up from 63.0872481508843%. The final checkpoint
retains original experiment `f0ed54580a90674b` and unchanged training provenance.

All **682** test predictions passed schema, ID, and answer validation. Kaggle
history confirms exactly one submission of `limu9_b5cdb0bbe3b7ec6c.csv`, with
description marker `LIMU9-b5cdb0bbe3b7ec6c`, at 08:06:48 UTC. Its status is
`SubmissionStatus.COMPLETE` and public score is **0.54385**. No private score is
available. The training follow-up automation was deleted after confirmation.

Evidence is under `extension/final`: `continuation_validation.json`,
`submission_validation.json`, `submission_receipt.json`, and
`submission_confirmation.json`. Do not restart training or submit again.

## Current instruction: search stopped; finalize the best available checkpoint

On 2026-08-31 the user explicitly requested: stop training the remaining search,
continue the best result for 200 additional epochs, and submit it to Kaggle.
This supersedes the requirement below to wait for all 50 trials.

- Original trials 1–25 and new laptop trials 26–33 completed: 33 checkpoints.
- Kaggle trials 38–42 completed: all five checkpoints downloaded and validated.
- Laptop trial 34 stopped after epoch 71; Kaggle trial 43 stopped after epoch 21.
  Both full resume snapshots are preserved. Neither partial trial beat trial 18.
- The laptop search processes were stopped; Kaggle version 2 cancellation was
  acknowledged. Do not restart either search or launch remaining trial IDs.
- `extension/search_stop.json` records the user instruction, metrics, checkpoint
  hashes, and cancellation state. Original and extension manifests remain unchanged.
- Best available result: original trial 18, validation accuracy 63.0872481508843%.

Finalization start/resume now uses:

```powershell
.\scripts\start_limu_search.ps1 -Extension -Finalize -StoppedSearch
```

The explicit stopped-search mode validates the 38 completed checkpoints against
their original manifests and checks both interrupted best scores before selection.
It preserves the winner's original experiment ID and feature/source hashes, trains
200 further epochs, retains the best validation checkpoint, validates all 682 test
answers, and submits once. The submission marker remains `LIMU9-b5cdb0bbe3b7ec6c`;
its description states that the search was stopped, not that all 50 trials finished.
The launcher refuses to restart a search with a `search_stop.json` marker.
Check `extension/finalization-process.json` and `extension/completion_progress.json`;
resume only finalization if its process exits before completion. The follow-up
automation has been updated to these instructions.

## Active revision: 12 additional laptop trials and 13 Kaggle trials

The user revised the remaining work on 2026-08-31 and explicitly approved the
private Kaggle upload (reply: "yeah" to the exact payload/destination question).
That approval remains valid. The former upload blocker is resolved; do not ask again.

Original laptop trials 1–25 have completed 100 epochs each. Their checkpoints,
manifest, source, and feature hashes remain unchanged. All 2,500 epoch records
were verified in `artifacts/models/limu9_search/laptop_completion_validation.json`.
Elapsed laptop search time was approximately 7 hours 10 minutes.

The active extension is `b5cdb0bbe3b7ec6c`, under
`artifacts/models/limu9_search/extension`. Its `limu9_experiment.json` retains the
completed points and pins the original manifest and all 25 checkpoint hashes:

- Trials 26–37: **12 new laptop points**, sampling seed **20260831**.
- Trials 38–50: **13 new Kaggle points**, sampling seed **20260832**.
- Every new point is checked against both new batches and all original 50 planned
  points, including the unrun original Kaggle points. All 50 retained/new points
  are distinct. The original, unrun Kaggle points are superseded.
- The training/validation seed remains **42** on both workers. Different sampling
  seeds do not change the fixed validation subjects or the model initialization seed.
- Every new trial runs 100 epochs; select across the original 25 plus the new 25,
  then run 200 additional epochs from the winner. Do not select prematurely.

`cuhkx.limu_extension` handles sampling and selection without modifying any original
training core file. The winning checkpoint retains its original experiment ID;
`final/winner_manifest.json` determines the correct manifest for continuation.

## Architecture and input

Each of the five wearables supplies acceleration XYZ, angular velocity XYZ,
and magnetic field XYZ. The original UCI LIMU-BERT checkpoint has six input
channels. It remains unchanged and frozen. `NineAxisLimuEncoder` adds a trainable
`Linear(3,72, bias=False)` magnetic residual to its 72-dimensional output. These
216 magnetic weights start at zero; they are trained, not pretrained.

After input LayerNorm, the shared per-device projection is exactly:

```text
72 -> Linear(72,128) -> GELU -> Linear(128,256) -> 256
```

Dropout follows the projection. Learned device embeddings preserve wearable
identity. A small question/candidate-conditioned gate uses projected sensor
features, mean candidate query, coverage, and gap quality. Missing devices have
zero weight. Weighted devices form each IMU temporal token. Relevance also scales
decoder values **after** LayerNorm so normalization cannot erase the gate.
Video, IMU, and skeleton retain independent three-layer temporal encoder groups;
the two-layer query decoder is shared across the six answer categories.
The video/text backbone is frozen. No large generative language model is trained.
This transfers RAVEN's query-guided fusion idea; it is not a RAVEN reproduction.

Input preprocessing follows the observed CSV units: acceleration in g is scaled
by `9.80665 / 9.8`, gyro degrees/second are converted to radians/second, and
magnetic microtesla values are divided by 100 for the trainable residual.
The original [UCI preprocessing code](https://github.com/dapowan/LIMU-BERT-Public/blob/master/dataset/uci.py)
converts acceleration to SI before the model normalization. The
[UCI data description](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions)
documents the original acceleration and gyro units.

Sensor CSV Euler angles and quaternions are not substituted for magnetic fields.
Duplicate timestamps are averaged. Interpolation targets 20 Hz and never crosses
gaps longer than 0.5 seconds. It cannot recover high-frequency motion absent from
the roughly 10 Hz recordings. Centered contexts use half a contiguous segment,
capped at 120 samples, clipped at boundaries. This retains changing local evidence
on short clips, where repeatedly encoding the complete clip would be nearly constant.
Pooling follows the 64 normalized video bins; exact video/IMU clock synchronization
is an assumption, not independently calibrated.

The cache stores 72 frozen inertial coordinates plus three mean scaled magnetic
values per device, followed by coverage/gap fields. This is a 385-coordinate
payload inside the existing 512-coordinate storage envelope. The trainable
magnetic residual is linear, so training after cached temporal means is equivalent
to applying it before mean pooling. The native IMU payload is never L2-normalized
as one padded vector. Source, weights, units, layout, and window policy are part of
the checkpoint's preprocessing contract. Mismatched test caches are rejected.

## Search protocol

- 50 distinct uniformly sampled points in total: 25 completed plus the 12/13 extension.
- Original sampling seed 42; new laptop/Kaggle sampling seeds 20260831/20260832.
- Original laptop trials 1–25; new laptop trials 26–37; Kaggle trials 38–50.
- Every trial executes 100 epochs; no early stopping.
- Batch size 32 on both workers; full precision, TF32 disabled.
- The same frozen feature archive and source hashes are required on both workers.
- Validation subjects: user20, user4, user8, user9; 894 validation questions.
- 4,087 training-table questions total, 18 subjects. No test labels are used.
- Rank by overall validation exact-match accuracy, then macro accuracy, then
  lowest trial number. Every candidate must have completed all 100 epochs.
- Start from the winning validation checkpoint and execute 200 **additional**
  epochs with its hyperparameters and fresh AdamW state. Keep the best validation
  checkpoint, including the starting weights if the continuation does not improve.
- Generate and validate all 682 test answers, then submit once to
  `cuhk-x-competition-large-model-track`.

The eight sampled active parameters are the three learning rates, weight decay,
and four sequence alignment/clustering parameters. Original unused search knobs
are omitted from the actual trial records. The complete points, splits, and
hashes are in the original manifest and `extension/limu9_experiment.json`.

CPU/GPU, PyTorch version, and each epoch's timing are recorded. Laptop Torch is
2.5.1+cu121; Kaggle may provide a different version. Equal seeds/configurations do
not imply bitwise equality across devices and library versions. Accuracy improvement
is unproven until the full search is evaluated.

## Verified before launch

- 66 model/preprocessing/training tests passed, plus the three search/Kaggle
  publication checks. Interrupted/resumed CPU training matched uninterrupted
  model weights exactly.
- Full-data laptop epoch: about 12 seconds, peak allocated GPU memory 4.17 GiB.
  Magnetic parameters updated and all six task categories trained successfully.
- Visual features, skeleton features, labels, IDs, and ordering are unchanged.
  One training recording with only a single IMU sample is now unavailable for
  IMU inference (four question rows); other modalities remain usable.
- Test preprocessing is ready and its contract matches training.
- Kaggle packaging was checked for both automatically unpacked and intact archives.

The official four pretrained checkpoint installations remain in
`third_party/limu_bert_original`. Existing feature files and model checkpoints are
preserved. That completed search used checkpoint format 26; retraining with the
mixed-activation multi-option scorer produces format 27 checkpoints.

## Operations and resuming

Local extension start/resume (does not launch a duplicate live process):

```powershell
.\scripts\start_limu_search.ps1 -Extension
```

Read `artifacts/models/limu9_search/extension/laptop/search_progress.json` and
`artifacts/models/limu9_search/extension/laptop-process.json` for progress and PID/log paths.
Epoch snapshots include model, AdamW, best validation state, and CPU/CUDA RNG state.
The laptop must remain powered and awake; no system power settings were changed.

Active Kaggle assets are staged at `artifacts/kaggle-limu9-extension-training` (about 1.16 GB).
Intended private dataset: `zafarnematov/cuhkx-limu9-training-assets`.
Intended private notebook: `zafarnematov/cuhkx-limu9-distributed-search`.
Only derived training features/labels, source, manifests, and public encoder
weights are included. Raw recordings, credentials, and test answers are excluded.

**Authorization:** automatic review originally rejected the upload. The user later
explicitly approved the approximately 1.16 GB package of derived training features,
labels, source and weights, plus checkpoints needed for resuming, to this exact
private dataset. The latest 12/13 instruction revises allocation, not authorization.
No training upload or notebook was present when checked before preparing the extension.
Always check remote status before retrying an uncertain upload or notebook push.

Create the approved private dataset, wait until ready, then push
the GPU notebook. Use the existing Kaggle CLI, never print credential contents:

```powershell
.\.venv\Scripts\kaggle.exe datasets create -p artifacts\kaggle-limu9-extension-training -r skip --quiet
.\.venv\Scripts\kaggle.exe datasets status zafarnematov/cuhkx-limu9-training-assets
.\.venv\Scripts\kaggle.exe kernels push -p kaggle/limu9-extension-training --accelerator NvidiaTeslaT4
```

If creation may already have succeeded, inspect `datasets list --mine --csv`
before retrying. Do not create duplicate datasets. Verify the published notebook
is private, GPU-enabled, and executing its training command, not just queued.
Use Windows backslashes (or a native resolved absolute path) for dataset upload
folders: this installed CLI's resumable-upload bookkeeping fails on forward slashes.

Launch verified on 2026-08-31: private dataset version 1 is ready; notebook version 2
is training trial 38 on Tesla T4 with Torch 2.10.0+cu128. Version 1 stopped before
training because Kaggle expanded the archive into `cuhkx_limu_source/project`.
Version 2 fixes only that notebook startup path. Three bootstrap tests cover the
intact archive, direct expanded folder, and archive-named expanded folder.
Do not regenerate/reupload the source package merely to update notebook startup.
Live API status can lag, and `kernels output` exposes completed outputs, not live
epoch files. If needed, inspect the private notebook's **Logs** tab in the signed-in
Chrome browser; startup metadata and per-epoch JSON appear there. The installed
SDK's generic `GetKernelSessionLogsStream` call returns 404 on this server.
The browser may display the same log event twice; identical epoch/timestamp records
are one event. Latest observed progress is saved under `extension/kaggle_live`.

The Kaggle worker exits cleanly at an eight-hour budget, after saving its current
epoch, so results can be exported and carried into another session. For a completed
or failed session, download/validate results and prepare a resume payload:

```powershell
.\.venv\Scripts\python.exe scripts/sync_limu_kaggle.py --run-root artifacts/models/limu9_search/extension --staging artifacts/kaggle-limu9-extension-training --stage-resume
```

This script **does not upload** anything. It consolidates completed Kaggle trials
under `artifacts/models/limu9_search/extension/kaggle` and stages checkpoint files alongside
the original assets in the same private dataset. Subject to the session's upload
authorization/approval, version that dataset, wait for ready, and push the same
notebook again. Never overwrite a RUNNING or QUEUED notebook. Inspect errors before
resuming; source/configuration changes must not silently mix search experiments.
For the fully completed 13-trial Kaggle worker, sync without `--stage-resume`.

Once all 50 trials are complete and the laptop worker has exited:

```powershell
.\scripts\start_limu_search.ps1 -Extension -Finalize
```

This launches `scripts/complete_limu_search.py --submit`: selection, 200 further
epochs, test inference, validation, and the user-authorized competition submission.
The finalization process needs network permission for the eventual submission.
Inspect `final/continuation_progress.json`, `completion_progress.json`,
`final/search_ranking.json`, and `final/submission_receipt.json` beneath the extension root.
The submission marker is `LIMU9-b5cdb0bbe3b7ec6c`. Submission history is checked
before posting; an unresolved attempt deliberately blocks automatic resubmission.
Do not report submission success before a verified receipt or matching Kaggle record.

A follow-up should stop once the submission is confirmed, or report any new blocker
that requires the user. It must never claim all work is complete while the search,
continuation, or submission remains pending.
