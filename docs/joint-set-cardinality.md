# Joint-set cardinality experiment

Parent: `experiment/shared-retrieval-pairwise-multi-mlp`, commit
`17aa6d531d16aa298e1895b75ff47abd5a65b773`.
Child: `experiment/joint-set-cardinality` in a clean worktree. Existing parent
workspace edits and untracked artifacts were preserved.

Only the active hierarchical Multi output head and the Multi set distribution,
optimizer parameter grouping, checkpoint compatibility marker, and diagnostics
change. Shared retrieval, modality encoders, all other category heads and losses,
and Clip Graph retain their original source.

The former distribution was P(size) times a subset softmax conditioned on size.
The new score for each canonical nonempty set is log P(size), plus log-sigmoid
membership evidence for included options and log-sigmoid negative membership
evidence for excluded options. One global log-softmax covers all 15 sets. The
existing NLL call is exactly cross-entropy on these scores; no auxiliary loss is
enabled. Inference uses the winning complete set.

The old evidence normalization and 257→256→128→128 per-option stack, followed by
pooled 256→256→128→4, are removed. The replacement pools decoder representations
directly using mean and maximum, then appends four sorted logits, three adjacent
gaps, mean and population standard deviation. The head is LayerNorm(521),
Linear(521,64), GELU, existing dropout, Linear(64,4).

| Parameters | Before | After |
|---|---:|---:|
| Trainable model | 6,560,775 | 6,379,801 |
| Cardinality-specific | 215,684 | 34,710 |
| Option scorer | 257 | 257 |
| Total Multi output head | 215,941 | 34,967 |

Reduction: 180,974 trainable parameters. Counts are computed by instantiating both
the parent source from Git and the current model, with matching non-Multi names
and shapes.

## Fixed training protocol

`scripts/train_joint_set_cardinality.py` reads Trial 36 directly from
`artifacts/models/format31_holdout_20260907/manifest.json`, verifies its completed
result against the campaign SHA256, and verifies the complete feature archive.
It never searches configurations or selects a checkpoint on validation data.

| Setting | Value |
|---|---|
| Shared/classification LR | 4.338211637490459e-05 |
| Multi LR | 0.00044393371515076145 |
| Sequence LR | 0.00020098518404286253 |
| Weight decay | 0.0003919457055017924 |
| Dropout | 0.05879083892766053 |
| Modality dropout | 0.13212106936207524 |
| Sequence pairwise weight | 0.1 |
| Sequence match temperature | 1.0 |
| Sequence drop percentile | 30.0 |
| Sequence Drop-DTW temperature | 0.1 |
| Sequence cluster temperature | 0.1 |
| Batch / seed | 16 / 42 |
| Optimizer | AdamW, betas (0.9,0.999), eps 1e-8, no AMSGrad |
| Scheduler | None; constant learning rates |
| Gradient clipping | Maximum norm 1.0 |
| Precision / sequence decoder | float32 / CTC |
| Epochs | 200; final epoch retained |

The last four sequence temperature/percentile settings remain in the exact Trial
36 configuration; Drop-DTW settings are inactive under its CTC decoder.

The frozen campaign's `final_epochs=200` and committed Format31 documentation
establish the final-refit duration. An untracked later refit script uses 100;
this experiment follows the requested established 200-epoch protocol.

All 4,087 questions are training data: single 1,238; Multi 809; emotion 809;
combination 790; sequence 308; object interaction 133. No holdout, cross-validation,
additional seeds, calibration fitting, test submission, or Clip Graph step runs.

Output: `artifacts/models/joint_set_cardinality_full_refit` in the data workspace.
Run without `--train` to prepare and print provenance; add `--train` once after
committing. Both modes require `--data-project` and `--output` absolute paths.
The runner explicitly imports the child worktree while using the existing venv.

Existing campaign feature caches are mapped read-only (raw arrays copy-on-write
for loader propagation). This avoids duplicate multi-gigabyte caches. Three
representative original 16-row normalization batches per stream matched the
cached CUDA results exactly, including the final short batch.

Every epoch saves model, optimizer, CPU/CUDA RNG, epoch, architecture and complete
run provenance atomically. Scheduler state is explicitly null because this
protocol has no scheduler. The previous resume checkpoint is also retained.
An OS lock prevents simultaneous duplicate runs. Reusing the same command resumes
the same run; it rejects changed provenance or an uncheckpointed restart. A
completed run is never retrained.

Final outputs include `final_200e.pt`, resumable checkpoints, per-question
predictions, epoch history, `training_statistics.json`, `multi_training_metrics.json`
and `result.json`. Multi cardinality metrics use the cardinality of the winning
set; the MLP's own argmax is a separate diagnostic. Set precision, recall and F1
are question-macro averages. All reported metrics describe training data and do
not estimate generalization.

## Verification before training

35 focused tests passed: actual-width CUDA forward/backward, finite nonzero
gradients into membership/cardinality/shared retrieval, all requested shapes,
stable extreme and tied logits, global normalization and explicit set equations,
all 15 subset roundtrips and candidate permutations, known metric/confusion
examples, checkpoint compatibility, prediction export, and bit-exact synthetic
resume equivalence. New modules and runner pass Ruff. Git diff whitespace checks
pass, preserving the repository's mixed source line endings.

The legacy `tests/test_stage2.py` cannot collect on the parent either: it imports
the removed `DEFAULT_CV_PATIENCE`. That unrelated test migration is outside this
experiment. Its set-loss behavior is covered by the new focused tests.
