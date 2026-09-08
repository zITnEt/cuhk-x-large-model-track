# Full MotionBERT + subject-wise Emotion V-REx

Implemented on `codex/joint-set-cardinality-motionbert`, based on `ca6bd62`.
See `motionbert-vrex-audit.md` for the pre-implementation audit. The actual parent
archive used handcrafted Skeleton, despite the initial ST-GCN++ assumption.
No parent branch, baseline cache, IMU, visual stream, Multi formulation or Sequence
formulation was replaced. Historical ST-GCN++ implementation remains available.

## Frozen extractor and feature contract

Official full MotionBERT, upstream revision
`705d3a95354db8bdb696b3492e47a3b5537174ff`, configuration
`configs/pretrain/MB_pretrain.yaml`. Vendored code differs only in its relative
DropPath import; Apache-2.0 license is retained in `src/cuhkx/vendor/motionbert/LICENSE`.
Author-linked Hugging Face mirror revision
`370a9196aa3c89198b134c82476143b01c0fb32c`, checkpoint
`checkpoint/pretrain/MB_release/latest_epoch.bin`, SHA256
`02a9ee017e5c9d688b5dd41e0055bddb75b6eee7f5eed326a8cdc6e5bf08eaf8`.
All 42,466,317 parameters load strictly, are frozen, and run in evaluation mode.

Input retains the existing H36M17 order (explicit identity mapping). Original XY
coordinates are centered and scaled with one isotropic q01/q99 bounding square
per contiguous segment. There is no perspective projection, axis inference,
per-frame centering or clipping. This is an orthographic XY proxy, not recovered
image coordinates; pretrained transfer quality is an empirical question.
The third input channel is 1 for valid observed joints and 0 otherwise, never Z.
Finite zero coordinates are legitimate. Person selection follows first valid
person then root-relative pose continuity; gaps over 0.5 seconds reset it.

Each segment of at most 243 frames is encoded once. Longer segments use 243-frame
chunks with stride 162, covering the tail, and average overlapping frame
representations. Valid joint representations are averaged and pooled into 64
recording-time bins. Empty bins remain masked. Exports with frame-number-only
filenames have no established clock; their recording is masked and logged.
No frame rate or camera calibration is invented.

Z stays in a 68-dimensional sidecar: each joint's root-relative Z mean, population
standard deviation, temporal-delta mean and population standard deviation.
Deltas do not cross long gaps. Values retain the source's unverified units.
The sidecar uses the exact same bins and validity policy as MotionBERT features.

Cache encoder: `motionbert_h36m17_xyconf_zaux_v1`. Per-recording NPZ writes are
atomic and verified against source contents and preprocessing identity on resume.
The row-aligned overlays hold `[N,64,512]`, `[N,64,68]`, `[N,64]` and question IDs.
They reference baseline visual/text/IMU arrays read-only instead of duplicating
them. The explicit `MotionBatch` sidecar preserves the `[B,6,64,512] video shape.
Skeleton remains exactly one of ten retrieval streams.

Train cache: 4,087 questions, 1,333 recordings, 1,272 usable Skeleton recordings.
Test cache: 682 questions, 208 recordings, 193 usable Skeleton recordings.
Both have zero NaN/Inf. Full per-recording availability and timing diagnostics
are preserved in the extraction reports.

## Model and objective

Existing Skeleton projection: LayerNorm(512), Linear(512,256) without bias,
LayerNorm(256), 132,608 parameters. Z adapter: LayerNorm(68), Linear(68,64), GELU,
existing dropout, Linear(64,256), 21,192 parameters. The last linear layer starts
at zero, making the initial token exactly equivalent to MotionBERT-only projection.

| Parameter group | Count |
| --- | ---: |
| Parent trainable | 6,379,801 |
| New trainable | 6,400,993 |
| Skeleton projection | 132,608 |
| Z adapter | 21,192 |
| Query decoder | 4,042,506 |
| Multi-specific | 34,967 |
| Sequence-specific | 266,497 |
| Other trainable | 1,903,223 |
| Frozen MotionBERT | 42,466,317 |
| Head + extractor combined | 48,867,310 |

Cached training loads only the 6,400,993-parameter head. V-REx adds no parameters.
For Emotion batches, compute each training subject's mean unreduced masked CE,
then `mean(subject_risks) + effective_lambda * var(subject_risks, unbiased=False)`.
This replaces ordinary Emotion CE without counting it twice. Other category
losses are unchanged. One subject has zero variance; no Emotion contributes zero.
Subject IDs come from authoritative recording paths. Validation never enters
the regularizer. The ramp starts at zero in epoch 1 and reaches target after
the chosen fraction of the total training length; refit preserves that fraction.

## Search and recovery

Artifacts: `D:/cuhkx-experiments/joint_set_motionbert_vrex` (C: lacks cache space).
The permanent split is 3,270/817, with validation subjects user1, user20, user5,
user7. Emotion has 646/163 rows. Full subject/category/class counts are saved.

Exactly 50 predetermined local configurations, 100 epochs each, seed 42 for
model training, sampler seed 20260908. No pruning, CV, extra seeds or per-trial
feature extraction. Parent ranges and constant AdamW rates are retained;
lambda is log-uniform `[1e-3,10]`, warmup fraction is one of `[0,.1,.2,.3]`.
The complete configuration list and space are immutable JSON files.
Parent selection is preserved: epoch selection uses overall exact then macro;
trial selection uses overall exact, lower validation NLL, lower trial ID.

Each epoch records train/validation category counts and accuracy/loss, CTC and
pairwise losses, gradients, V-REx components, subject Emotion risks, confusion
matrices, and compressed per-example Emotion predictions. Selected and final
checkpoints retain all-category scores plus Emotion candidate representations
and pair/six-way fusion weights. An analysis-only subject probe follows selection.

An OS lock rejects duplicate workers. Latest and previous resumable checkpoints
preserve model, optimizer and CPU/CUDA RNG states. Metrics/snapshots are written
before committing the latest state. Failed configurations retain exception logs;
they do not count as completed and final refit cannot start until all 50 succeed.
The final model starts fresh with selected hyperparameters, all 4,087 questions
and 200 epochs. It is labeled final epoch 200, not validation-selected. Inference
then generates and validates a local submission with hashes; no Kaggle upload.

Commands, from this worktree using the parent's virtualenv:

```powershell
../../.venv/Scripts/python.exe scripts/run_motionbert_vrex.py prepare
../../.venv/Scripts/python.exe scripts/run_motionbert_vrex.py extract
../../.venv/Scripts/python.exe scripts/run_motionbert_vrex.py preflight
./scripts/start_motionbert_vrex.ps1
```

The same launcher safely resumes. It retains timestamped logs. The hourly Codex
monitor checks progress and interruption; it must not bypass preflight.

## Verification and current training gate

66 active tests pass with no skips, including real checkpoint determinism,
Z/confidence independence, every joint mapping, chunk overlap/tail coverage,
cache reuse, missing timing, all six category paths, V-REx scope and exact resume.
Real cached data passed a bounded 24-example one-epoch integration test and a
two-example test-cache checkpoint-reload inference test.

Full-suite collection has three inherited errors (removed Radar/CV/UniVTG APIs).
Among collectable tests, the unchanged parent has 38 failures and 4 skips out of
136; this child has the identical 38 failures and 4 skips out of 156. There are
zero new failures. Three additional earlier failures were C: free-space guards;
moving temporary test files to D: resolved those without changing code.
All XML and failure logs are retained. Legacy tests were not deleted or hidden.

The user's specification explicitly requires all tests to pass before expensive
training. Therefore the search remains gated on either repairing those inherited
tests or explicit approval for the verified no-new-failures criterion. Preflight
requires a recorded authorization if the full suite is not green.

`final_report.md` and `final_report.json` are generated only after the complete
search/refit/submission pipeline. They preserve historical comparisons and state
which conclusions cannot be inferred: MotionBERT and V-REx are changed together,
so their separate causal effects require additional controls, and baseline fusion,
per-subject risks and subject probes cannot be invented.
