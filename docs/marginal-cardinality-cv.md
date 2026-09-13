# Joint marginal cardinality supervision, lambda 0.3

Parent: `experiment/joint-set-cardinality` at `0820c5d`.
Child: `codex/joint-cardinality-marginal03-5fold`.

The Multi training objective is exact-set NLL plus 0.3 times cardinality NLL.
Cardinality probabilities are obtained by log-sum-exp over all canonical sets
of each size in the final normalized 15-set distribution. This does not apply
cross-entropy directly to the raw cardinality tower. No parameters are added,
and inference continues to choose the winning complete set.

The objective is equivalent to weighting final marginal cardinality NLL by 1.3
and conditional membership NLL by 1.0. The optional hyperparameter
`multi_marginal_cardinality_weight` defaults to zero for existing callers.
Training/evaluation logs record set NLL, cardinality NLL and the weighted total.
Resume rejects a changed auxiliary weight. R-Drop combinations are deliberately
rejected for this isolated experiment.

The fixed runner reads Trial 36 from the parent's archived holdout manifest:
shared LR 4.338211637490459e-05, Multi LR 0.00044393371515076145,
Sequence LR 0.00020098518404286253, weight decay 0.0003919457055017924,
dropout 0.05879083892766053, modality dropout 0.13212106936207524,
Sequence CTC plus pairwise weight 0.1. All other parent hyperparameters remain.
The fixed duration is 150 epochs, matching the `single-delta-option-scorers`
Trial-36 refit protocol. There is no hyperparameter search.

Five subject-disjoint folds use the existing splitter with seed 42. Every one
of the 4,087 questions is validation exactly once; subjects and recordings never
cross a fold boundary. Each fold trains a fresh model for 150 epochs, batch 16,
seeds 42 through 46, AdamW with constant learning rates, float32 and norm clipping
at 1.0. There is no hyperparameter search. Both the best validation checkpoint
and final epoch are saved, with resumable optimizer and RNG state every epoch.
OOF predictions use each fold's selected checkpoint; these are tuning estimates,
not nested-CV estimates of the complete prior model-selection procedure.

## Run or resume

Use the parent virtualenv. Paths below refer to the existing local artifacts:

```powershell
C:/Users/User/Desktop/cuhk-x-large-model-track/.venv/Scripts/python.exe -u `
  scripts/train_marginal_cardinality_cv.py `
  --features D:/cuhkx-experiments/joint_cardinality_marginal03_5fold/inputs/stage2_train_hierarchical_aux12_v2.npz `
  --campaign C:/Users/User/Desktop/cuhk-x-large-model-track/artifacts/models/format31_holdout_20260907 `
  --cache-manifest D:/cuhkx-experiments/joint_set_motionbert_vrex/modal-transfer-manifest.json `
  --output D:/cuhkx-experiments/joint_cardinality_marginal03_5fold/training `
  --train
```

Omit `--train` for checksum verification and split preflight. The original train
feature archive was recovered from its local migration backup and SHA-256
verified against the parent campaign. Existing feature banks are verified against
the migration manifest and reused read-only (raw arrays use copy-on-write).
No encoder extraction or modification of old run outputs is required.

A process lock prevents duplicate workers. The runner requires committed source,
records source/input hashes and rejects changed resume provenance. It runs folds
sequentially on the local GPU. `progress.json` reports the active fold/epoch;
each fold writes `history.jsonl`, `resume.pt`, `best_model.pt`, `final_150e.pt`,
prediction diagnostics and `result.json`. The complete run writes
`oof_predictions.jsonl` and aggregate metrics in the top-level `result.json`.
