# Overfitting diagnosis and R-Drop pilot

## What the evidence says

The selected format-26 model is `artifacts/models/limu9_search/extension/final/final_200e.pt`.
Its architecture and exact-match objective are recorded in
[`current-model-objective-2026-08-31.md`](current-model-objective-2026-08-31.md).
The objective remains overall exact QA accuracy on unseen subjects, with complete
set correctness for multi and one correct answer for emotion. This experiment
does not change the selected checkpoint or submit predictions.

Re-evaluating that checkpoint with dropout disabled gives:

| Category | Training exact | Held-out-subject exact | Gap |
| --- | ---: | ---: | ---: |
| Multi | 591/635 = 93.07% | 86/174 = 49.43% | 43.65 percentage points |
| Emotion | 531/635 = 83.62% | 83/174 = 47.70% | 35.92 percentage points |

These are substantial generalization gaps. They do not establish that all of
the difference is memorization: validation deliberately contains different
subjects, so domain shift and differing example difficulty also contribute.

The strongest reasons to suspect excessive capacity and task shortcuts are:

1. The frozen backbones feed a head with **10,217,716 trainable parameters**.
   The training partition has 3,193 QA rows but only **1,038 distinct recordings
   from 14 subjects**. Repeated questions about a recording do not supply new
   independent motion observations. Validation has 894 questions from 295
   recordings and four subjects: user20, user4, user8 and user9.
2. The architecture has three separate three-layer temporal encoder stacks
   (visual, IMU, skeleton) and a shared two-layer candidate decoder. This is
   considerable capacity relative to the independent training data. Single,
   combination and object training accuracy is already approximately 100%.
   The temporal encoders and query decoder alone hold about 9.22 million
   parameters, or 90.2% of the trainable model. In contrast, the two cardinality
   networks together contain only 29,444 parameters. A capacity reduction
   should therefore target the shared representation stacks, not just the final
   count classifier.
3. Multi has a specific generalization problem in set size. Cardinality-head
   accuracy is 93.70% on training versus 56.90% on validation. Supplying the
   true count while retaining the model's option ranking raises validation
   exactness to 140/174 = 80.46%. That is a label-assisted diagnostic, **not a
   deployable result or a forecast**. It points toward count estimation and
   set calibration as major error sources.
4. Emotion here mostly means action manner: slowly, calmly, hurriedly, etc.
   The skeleton features use frame differences after resampling to fixed bins;
   they do not explicitly supply elapsed seconds. Weak physical speed/effort
   cues could encourage subject, action or text shortcuts. This is a hypothesis,
   not a measured causal attribution.

An additional label-coverage check finds 53 distinct correct emotion texts in
training and 42 in validation. Only three validation questions use texts absent
as correct training answers (diligently: one, lightly: two). Twenty validation
questions have a correct text with at most five correct training occurrences,
including those three. Sparse supervision is relevant, but unseen correct-label
texts alone cannot explain the 91 emotion errors. This check does not say
whether those texts appeared as distractors or were known by the frozen encoder.
Counts are saved in the pilot's `emotion_label_coverage.json`.

The baseline already uses dropout 0.1, modality dropout 0.15, and AdamW weight
decay 0.006776586736128575. It selects the best validation checkpoint; the
200-epoch continuation selected epoch 45, not epoch 200. Therefore “enable
dropout” or “select an earlier checkpoint” alone is not a new treatment.
Sequence is a different problem: the parent gets only 16/239 training questions
correct and 6/69 validation questions correct. Its poor performance is not
explained by the same high-training-accuracy overfitting pattern.

## Treatment and matched control

[R-Drop (NeurIPS 2021)](https://proceedings.neurips.cc/paper/2021/hash/5a66b9200f29ac3fa0ae244cc2a51b39-Abstract.html)
trains two stochastic dropout passes of the same example and penalizes their
disagreement. Our opt-in implementation uses

`0.5 * (NLL(p1, y) + NLL(p2, y)) + alpha * 0.5 * (KL(p1 || p2) + KL(p2 || p1))`.

- Emotion uses the probability distribution over valid answer candidates.
- Multi uses the complete normalized distribution over all 15 nonempty sets,
  so both membership and cardinality receive consistency gradients.
- Both passes use the same modality mask. Only ordinary internal dropout
  differs; there is no temporal speed augmentation that might change a manner
  label. Both distributions receive gradients.
- The pilot applies the penalty only to multi and emotion. All six categories
  continue normal joint training, and shared weights can therefore affect all
  six tasks.
- `rdrop_weight=None` preserves the existing one-pass training path.
  `rdrop_weight=0` is the matched two-pass supervised control.
- Each arm starts from the same selected parent weights, initializes a fresh
  optimizer with the parent's learning rates and weight decay, and uses seed
  42, batch size 32 and 20 epochs. The treatment uses alpha 1.0.
- Both arms perform two passes for the target categories. This isolates the
  agreement term from the extra stochastic passes. This comparison is not a
  comparison of the full R-Drop recipe against one-pass training from scratch.
- Selection uses overall validation exact match, then macro exact match as
  tie-break. The parent is eligible as epoch zero, so a worse continuation
  cannot displace it. We do not independently pick each category's best epoch.

This is a bounded continuation pilot on one reused development split, not an
independent confirmation of generalization. The parent and its hyperparameters
were already selected on these validation subjects. Any promising result needs
subject-grouped cross-validation or an untouched subject holdout before a
strong claim. A negative result would not rule out R-Drop applied from the
start of training or other regularization strengths.

## Implementation and reproducibility

- Loss: `src/cuhkx/regularization.py`.
- Opt-in integration: `_fit_shared_categories` in `src/cuhkx/stage2_head.py`.
- Paired experiment: `src/cuhkx/regularization_experiment.py`.
- Tests: `tests/test_regularization.py`, including finite gradients with masked
  options, gradients to both multi subheads, and exact resume behavior.
- Outputs: `artifacts/models/rdrop_pilot_20260831/`.
- Log: `artifacts/logs/rdrop_pilot_20260831.log`.

The output manifest captures the parent hash, feature hash, split subjects,
hyperparameters by parent reference, and hashes plus copies of all package
source files used by the pilot. Source changes between arms cause a refusal
to compare. Existing source-pinned search manifests are not rewritten to make
them accept the changed trainer. Use a new experiment identity for this code.

```powershell
.\.venv\Scripts\python.exe -u -m cuhkx.regularization_experiment `
  --features artifacts/features/stage2_train_64w_limu9_skeleton.npz `
  --head artifacts/models/limu9_search/extension/final/final_200e.pt `
  --manifest artifacts/models/limu9_search/extension/final/winner_manifest.json `
  --output artifacts/models/rdrop_pilot_20260831 `
  --epochs 20 --weight 1
```

The output directory must not already exist. A repeat should use a new directory.

Verification: all **109 repository tests passed**, including the new R-Drop tests.
The added loss, runner and test file also passed Ruff. Default training and
inference formats remain unchanged; the consistency term is opt-in and adds no
inference passes.

## Next experiment if continuation does not help

Do not immediately launch a large search on the same validation subjects. The
more informative next comparison is regularization from the start of head
training, using the same fixed frozen features and a predeclared subject-grouped
evaluation. Test one change at a time: ordinary dropout 0.1 versus 0.2, weight
decay about 0.0068 versus 0.02, or one rather than three layers in each temporal
encoder. These values are candidate treatments, not validated optima. Reducing
width would also require fresh training because checkpoint tensor shapes change.

Training from the start matters: this pilot begins after the model has already
learned its training shortcuts. It asks whether a short continuation repairs the
selected model, not whether regularization prevents those shortcuts. For emotion,
physical duration and speed features remain a separate representation experiment;
regularization cannot recreate information absent from the feature cache. For
multi, separately calibrated count and within-count energies remain a small
diagnostic experiment, with calibration fitted inside training folds rather than
on the final evaluation subjects.

## Results

Both arms completed 20 epochs. The best *new* checkpoint in each arm, selected
by overall exact match rather than category-specific peaks, was:

| Checkpoint | Continuation epoch | Overall exact | Multi exact | Emotion exact |
| --- | ---: | ---: | ---: | ---: |
| Original parent | 0 | 63.98% | 49.43% | 47.70% |
| Two-pass control, best new epoch | 11 | 63.76% | 45.98% | 45.40% |
| R-Drop alpha 1, best new epoch | 20 | 62.86% | 45.98% | 43.68% |

Neither continuation beats the parent. Under the predeclared selection rule,
**both arms retain epoch zero**, so the saved selected states reproduce the
parent's performance. The new-epoch rows above come from the full epoch histories;
they are not the retained output checkpoint scores. R-Drop's best new epoch is
0.89 overall percentage points below the best new control epoch and 1.12 points
below the parent. This pilot provides **no evidence of a validation benefit**
from adding this strength of R-Drop at this stage of training.

Keep the original parent selected. Do not interpret the result as proof that
regularization cannot help: this is one strength, one seed, one reused split,
and a short continuation with freshly initialized optimizer state. It also does
not measure whether the terminal model's training gap shrank; training evaluation
is recorded for the selected checkpoint, which remains the parent.

The parent SHA-256 was verified unchanged:
`fc272b06833479e73c1daa19b1a186aaf56fd819410af7a26c7cbea4990c4f41`.
No submission was generated or sent. Full selected-checkpoint metrics are in
`comparison.json`; epoch metrics are in `two_pass_control_history.json` and
`rdrop_history.json` under the pilot output directory.
