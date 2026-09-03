# Opt-in sequence CTC and multi calibration

Implemented in `stage2 train-head`. Neither option changes an existing checkpoint,
starts a training run automatically, nor establishes an accuracy improvement.
The usual DropDTW path remains the default. New runs retain the repository's
current architecture defaults; these may differ from the selected historical
checkpoint, whose saved architecture is always respected when loading it.

## Multi: calibrate count and membership separately

The existing exact-set distribution is retained:

```text
P(S) = softmax(count_logits / T_count)[|S| - 1]
       * softmax(sum(option_logits / T_option in S), over sets of size |S|)
```

Two positive temperatures are fitted by minimizing exact-set NLL. Each is bounded
to [0.05, 20], and identity temperatures are retained if optimization cannot improve
the calibration NLL. The backbone is frozen during this fit. There are still 15
nonempty candidate sets and exact MAP decoding; no independent thresholds.

Positive scaling cannot change the option ranking or the count head's own argmax.
It can change the final MAP set by changing the relative confidence of the count
and within-count distributions. It cannot repair poor action evidence or a bad
option ranking. Lower calibration NLL does not guarantee higher exact accuracy.

Use `--multi-calibration-subjects user1` (one or more subject IDs). The trainer:

1. Creates the usual subject-held-out validation split before reserving calibration.
2. Rejects unknown subjects and any overlap with validation subjects.
3. Removes **every question** belonging to calibration subjects from weight fitting
   and checkpoint selection, including their non-multi questions.
4. Selects the uncalibrated checkpoint using the existing validation procedure.
5. Fits the temperatures once on the reserved subjects' multi questions.
6. Stores temperatures, fitting diagnostics, calibration IDs and all three subject
   partitions, then reports calibrated validation accuracy without reselecting a model.

This currently requires `--folds 1`. The validation set is used for model selection,
so it is not an unbiased final test set. Use a separate test set or nested subject
folds for final claims. Do not attach temperatures fitted on in-sample predictions
to the existing selected checkpoint: its training subjects were not reserved.

The checkpoint keeps `uncalibrated_selection_report` and the original search
scores, while `report.multi` describes calibrated predictions. Calibration fitting
metrics are explicitly named `fit_*`; they are not held-out performance claims.

## Sequence: four dynamic actions plus blank

Use `--sequence-decoder ctc`. The existing candidate-conditioned window scorer
produces four action logits. A new shared linear scorer produces the fifth, blank
logit from the mean of the candidate-conditioned fused timelines. This preserves
option relabeling equivariance and uses the existing modality/quality masks.

Training uses gold-order CTC negative log-likelihood, summed across the target's
actions and averaged across examples. This replaces the sequence DropDTW and
clustering losses for the experiment. Shared temporal encoders and the query
decoder remain trainable. Existing synchronized time reversal and modality dropout
are retained. At least four temporal windows are required.

Inference sums CTC path probabilities for **all 24 four-action permutations** and
returns the highest scoring valid order. Repeated consecutive emissions and blank
gaps are allowed internally; omitted, duplicated or extra actions cannot occur in
the final answer. Fold ensembling conditions each fold's scores on the 24 valid
orders before averaging. Blank is a learned alignment state, not a supervised
background label. Existing DropDTW temperature fields are ignored by CTC.

The optional decoder is recorded in `heads.shared.architecture.sequence_decoder`.
Legacy format-26 checkpoints omit it and load strictly as DropDTW with no new
parameters. CTC training resumes require the same explicit decoder setting.

## Run from the existing frozen feature cache

Example PowerShell command (choose a calibration subject outside your seed's
validation split; the code refuses overlap):

```powershell
.venv\Scripts\python.exe -m cuhkx.stage2 train-head `
  --features artifacts/features/stage2_train_64w_limu9_skeleton.npz `
  --output artifacts/models/ctc_calibrated_experiment.pt `
  --epochs 30 --search-points 1 --seed 42 --folds 1 `
  --sequence-decoder ctc --multi-calibration-subjects user1
```

For calibration alone, omit `--sequence-decoder ctc`. For CTC alone, omit
`--multi-calibration-subjects`. With neither flag, training follows its prior path.
Thirty epochs is an example experiment duration, not a validated optimum.

For a controlled comparison, train DropDTW and CTC with the same feature cache,
architecture, seed, hyperparameters, epoch budget and reserved subjects. Compare
multi accuracy before/after calibration on the **same** selected checkpoint.
Do not attribute differences against the historical winner solely to these ideas
if architecture or training subjects also changed. First verify CTC can overfit a
small training subset, then evaluate subject-held-out exact sequence accuracy.

Inference detects the saved configuration automatically:

```powershell
.venv\Scripts\python.exe -m cuhkx.stage2 predict `
  --features artifacts/features/stage2_test_64w_limu9_skeleton.npz `
  --head artifacts/models/ctc_calibrated_experiment.pt `
  --output artifacts/submissions/ctc_calibrated_experiment.csv
```

## Verification

`tests/test_ctc_calibration.py` checks exhaustive CTC path sums, blank gaps,
reversal and option relabeling, shared-encoder gradients, legacy/CTC checkpoint
round trips, deterministic CPU resume, calibration normalization and count
marginals, parameter bounds, subject separation, training and submission inference.

```powershell
.venv\Scripts\python.exe -m pytest tests/test_ctc_calibration.py tests/test_stage2.py `
  tests/test_sequence_experiment.py tests/test_regularization.py tests/test_action_change.py `
  -q -p no:cacheprovider --basetemp artifacts/tmp/pytest-ctc-calibration
```

Method references: [CTC (Graves et al.)](https://www.cs.toronto.edu/~graves/icml_2006.pdf)
and [temperature scaling (Guo et al.)](https://proceedings.mlr.press/v70/guo17a.html).
The separate option/count temperatures are an adaptation to this model's
factorized set distribution.
