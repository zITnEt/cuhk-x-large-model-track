# Emotion action-change auxiliary training

The proposed auxiliary regression loss is now an opt-in implementation. Default
Stage 2 training and inference are unchanged. This feature does not implement the
paper's action-conditioned attention or replace emotion cross-entropy.

## What runs

- The existing shared model produces candidate representations `[B, C, 256]`.
- The existing emotion scorer produces classification logits and receives CE.
- A separate training-only `Linear(256, 1)` predicts scalar change scores.
- For eligible examples, its targets are delta for the correct candidate and
  zero for the other offered candidates. Invalid candidate slots are excluded.
- Delta is `norm(g(action manner) - g(action)) * abs(cos(g(action), g(manner)))`.
  The text encoder is frozen; this is not a physical motion measurement.
- Auxiliary MSE is averaged over valid candidates, then over the **full emotion
  batch**, with zero contribution from ineligible examples. Training uses
  `CE + weight * auxiliary_MSE`.
- The regression gradient reaches the shared decoder, visual output adapters, and trainable
  sensor temporal encoders. The frozen UniVTG visual encoder is never updated.
  Both scorer parameters and shared parameters are included in gradient clipping.
- All six categories train normally. Only emotion receives the auxiliary term,
  but shared-weight changes can affect the other categories.
- Inference uses the existing emotion scorer only. Regression parameters are
  stored separately from the inference state dictionary; current heads use format 29
  because of the conditioned V-JEPA fusion and full-resolution sequence upgrade.

Implementation: `src/cuhkx/action_change.py`, `action_change_cache.py`,
`action_change_experiment.py`, and `_fit_shared_categories` in `stage2_head.py`.
The original example imports the production loss rather than maintaining a copy.

## Build the training-only target cache

Run from the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m cuhkx.action_change_cache `
  --features artifacts/features/stage2_train_64w_limu9_skeleton.npz `
  --manifest artifacts/models/limu9_search/extension/final/winner_manifest.json `
  --train-csv data/raw/Training/training_qa.csv `
  --output artifacts/features/action_change_targets_20260831.npz
```

This command has already been run for the current split. Reuse that cache; the
builder refuses to overwrite it. A different split or feature cache needs a new
output path and freshly generated targets.

The builder reads small annotation arrays from the existing feature archive,
checks its hash against the split manifest, and joins training emotion/multi
questions by source and recording path. Paths are join keys, not text features.
It uses only training answers and accepts one annotated positive multi option.
Multiple-positive and ambiguous/missing paired rows are excluded. One positive
option is still weak supervision, not proof that the clip contains only one action.

Only the InternVideo2 **text tower** is loaded; no video or sensor features are
re-extracted. The pretrained checkpoint must already be cached. The feature model
id and upstream revision must match. Prompts use lowercase action phrases, manner
words and action-plus-manner phrases, without QA instruction boilerplate.

Default target normalization divides by the median of eligible training deltas.
The scale is recorded in the cache; it is not estimated from validation data.
`--normalization none` retains raw values. Normalizing the target scale changes
the useful auxiliary weight, so do not compare weights across policies blindly.

The real cache contains 259 eligible rows and 291 unique text prompts. Raw delta
minimum/median/maximum: approximately 0.02442 / 0.04552 / 0.10730; zero targets: 0.
All 635 emotion training rows still receive CE. The 174 validation emotion rows
receive no auxiliary supervision.

Cache metadata includes QA identities, the validation partition, training pair
texts, feature/CSV/checkpoint/source hashes, prompt policy and normalization.
Alignment is by QA id, not row position. Changed annotations, a different split,
duplicate ids, nonfinite targets or validation-row eligibility are rejected.

## Train a new model

```powershell
.\.venv\Scripts\python.exe -m cuhkx.action_change_experiment `
  --features artifacts/features/stage2_train_64w_limu9_skeleton.npz `
  --base-head artifacts/models/limu9_search/extension/final/final_200e.pt `
  --manifest artifacts/models/limu9_search/extension/final/winner_manifest.json `
  --targets artifacts/features/action_change_targets_20260831.npz `
  --variant text --weight 0.1 --epochs 100 --batch-size 32 --seed 42 `
  --output artifacts/models/action_change_text_100e
```

The default is **fresh shared-head training** (`--initialization scratch`).
`--base-head` supplies the original feature contracts and selected learning rates
and weight decay, not starting weights in this mode. A separately requested
`--initialization parent` loads its weights and makes the parent eligible at epoch
zero; do not confuse that continuation experiment with training from scratch.

The default auxiliary weight 0.1 is an initial treatment, not a validated optimum.
Dropout 0.1 and modality dropout 0.15 remain unchanged. R-Drop is disabled, and the
core trainer rejects combining it with this experiment to avoid an ambiguous loss.

For the planned ablation, run the same command with separate output directories:

| Variant | Effective auxiliary weight | Positive regression target |
|---|---:|---|
| `--variant ce` | 0 | Unused for optimization |
| `--variant fixed --weight 0.1` | 0.1 | 1 |
| `--variant text --weight 0.1` | 0.1 | Cached normalized delta |

All arms create the same auxiliary scorer without advancing the normal training
RNG stream. The CE control therefore preserves the original training trajectory.
Its auxiliary MSE is logged for diagnostics but is not backpropagated.

## Checkpoints and resume

Each run writes:

- `manifest.json`: settings, split, target/source hashes, runtime, experiment id.
- `source/cuhkx/`: exact package-source snapshot.
- `resume.pt`: terminal model, auxiliary scorer, optimizer, CPU/CUDA RNG states,
  best model/scorer states and authoritative epoch history, saved atomically.
- `best.pt`: ordinary inference-compatible checkpoint selected by overall exact
  accuracy, with macro exact as tie-break. The auxiliary scorer is metadata outside
  `heads.shared.state_dict`; it is not an inference dependency.
- `history.json`: epoch/category validation scores and emotion CE, auxiliary MSE,
  weighted auxiliary contribution, full emotion rows and eligible rows.
- `results.json`: train and validation metrics for the selected checkpoint.

To extend an existing run, repeat its command with **the same output directory**,
add `--resume`, and increase `--epochs` to the desired **total**, not additional,
epoch count. For example, resuming a 3-epoch run with `--epochs 100` trains epochs
4 through 100. Without `--resume`, existing output directories are rejected.

Source code, cache content, split, seed, variant, weight, initialization, batch size
and recorded runtime must remain identical. A changed contract is rejected rather
than silently loading incompatible optimizer/auxiliary state. If package source
changes after launch, use the captured source to reproduce/continue the run or
start a new experiment; do not rewrite an old manifest's hashes.

The existing `cuhkx.stage2 predict` workflow can use `best.pt` with matching test
features. Neither training command makes a submission or replaces the selected
production checkpoint. No target cache is needed for prediction.

## Validation and limits

All 114 repository tests passed after integration. Tests cover the numeric loss,
masked options, frozen targets, option permutation, held-out-label exclusion,
cache alignment/leakage rejection, exact CE-control equivalence, shared-layer
updates, separate auxiliary weights, strict inference loading, and exact resume.

A short three-epoch-per-arm run on the real cached features is used as an
integration check. It is far too short to claim improved generalization. Its
outputs live under `artifacts/models/action_change_20260831/`.

The three-epoch comparison completed successfully:

| Variant | Selected epoch | Overall validation exact | Emotion validation exact |
|---|---:|---:|---:|
| CE | 2 | 29.64% | 27.59% |
| Fixed target | 2 | 29.31% | 28.74% |
| Text-derived target | 3 | 31.32% | 27.59% |

These are freshly initialized heads, not continuations of the 63.98% selected
model. All are undertrained; the text-derived arm shows no emotion gain in this
check. The original three-epoch results are preserved in
`three_epoch_comparison.json`. The text arm is additionally resumed to total
epoch four to verify the real-cache resume path; use the preserved comparison
when comparing equal training budgets.

For an accuracy claim, compare sufficiently trained matched arms on subject-disjoint
folds, selecting one common checkpoint by overall exact QA accuracy. The current
validation subjects and base hyperparameters were previously used for model
selection, even when the new weights start from scratch. Watch emotion and multi
accuracy, other-category regressions, per-subject results, and text-only shortcuts.
No gain is assumed from the paper or from a lower auxiliary training loss.
