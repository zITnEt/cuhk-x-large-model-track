# Controlled configuration-27 experiment (Format 31)

Branch: `experiment/shared-retrieval-pairwise-multi-mlp`, based on
`experiment/vjepa2-gated-fusion` at `2e1c8d7`. No production training or new
hyperparameter search is launched by preparation.

## The three changes

1. Each of the two hierarchical decoder blocks has four distinct retrieval MHA
   modules: IV2, V-JEPA2, IMU, and Skeleton. The IV2 module is called separately
   on each of its four memories; the V-JEPA module does the same. Blocks never
   share parameters with one another. All eight visual input projections and
   ten modality embeddings remain independent. The ten retrieval outputs still
   pass through four visual-pair fusions, six-way fusion, and one fused residual.
2. The training loss for sequence is `CTC + 0.1 * pairwise_BCE`. For each action,
   softmax over time produces an expected time on native window indices 0..63.
   For each existing unordered action pair, the logit is expected-time(right)
   minus expected-time(left), divided by the existing pairwise temperature 1.0.
   Time-softmax temperature is also 1.0. Existing six-pair targets are reused;
   the blank is excluded. No new learned head, detached times, or inference change.
3. Cardinality phi is `257 → 256 → 128 → 128`, with GELU/dropout after the first
   two linears. Mean/max pooling gives 256 dimensions. Rho is
   `LayerNorm(256) → 256 → 128 → 4`, with GELU/dropout after the first two linears.
   Both use the model dropout. Option scores and the normalized 15-set decoder
   are unchanged.

Native lengths remain IV2 64, V-JEPA 32, IMU 64, Skeleton 64. Hidden size is 256,
attention heads 4, decoder blocks 2. The two-layer dilated sequence Conv1D,
token-quality weighting, masking, candidate self-attention, FFN, category heads,
CTC blank and exact 24-order inference, sensor processing, and modality dropout
are unchanged. `PreviousSharedCategoryMISTHead` is not edited.

## Parameter accounting

| Item | Parameters |
|---|---:|
| Format-30 model | 9,533,063 |
| Removal of 12 cross-attention modules | −3,158,016 |
| Old cardinality MLP | 29,444 |
| New cardinality MLP | 215,172 |
| Cardinality increase | +185,728 |
| Format-31 model | **6,560,775** |
| Net change | **−2,972,288** |

There are four unique cross-attention modules per block and eight total, in
addition to the unchanged candidate self-attention modules. Pairwise loss adds
zero parameters.

## Prepare without training

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m cuhkx.controlled_retrieval_experiment prepare
```

This reads the original search manifest, selects only configuration 27, verifies
the feature checksum and subject-disjoint folds, copies a frozen source snapshot,
and saves the new manifest and parameter report under
`artifacts/models/shared_retrieval_pairwise_multi_mlp_config27`.
It does not load old weights or start training. Existing prepared outputs are
not overwritten. Use a different `--output` directory to prepare revised code.

## Run only when requested

```powershell
.\.venv\Scripts\python.exe -m cuhkx.controlled_retrieval_experiment run
```

The command uses the prepared source and manifest, and resumes if interrupted.
It runs one configuration over the original three folds, **100 epochs per fold**,
matching the 100-epoch search baseline—not the later all-data 200-epoch model.
Initialization is fresh, seed 42 + fold, batch size 16. Unmodified settings are:

| Setting | Value |
|---|---:|
| Classification/shared LR | 0.00010144270257688267 |
| Multi LR | 0.00048636323945379785 |
| Sequence LR | 0.0006435618711452547 |
| Weight decay | 0.011873806512263115 |
| Dropout | 0.07693523648897414 |
| Modality dropout | 0.279002961284402 |
| New sequence pairwise loss weight | 0.1 |

The cached archive remains `artifacts/features/stage2_train_hierarchical_aux12_v2.npz`.
No re-extraction or feature-format change is needed (feature format remains 7).

Every epoch retains the existing losses, gradients, train-eval/validation reports,
timing, memory, and optimizer/RNG resume checkpoint. Sequence statistics add
`ctc_loss`, `pairwise_loss`, `weighted_pairwise_loss`, and `total_sequence_loss`.
Validation exact and pairwise accuracy still use the original CTC decoder.
Selected checkpoints retain evaluation-mode train and validation prediction ledgers.

## Compatibility and comparison limits

Head/checkpoint format is bumped from 30 to 31. Shared-head architecture metadata
also requires `architecture_version=31`; old saved heads and old resume states fail
explicitly. Loading stays strict. Resume also rejects a changed pairwise weight.
Format-30 checkpoints must use their original branch/frozen source.

- Keep epochs, folds, archive, seed, hardware/runtime, and selection procedure matched.
  The manifest preserves the original settings and checksums. The same seed cannot
  make every unchanged tensor's initialization identical: changed module sizes consume
  different random draws. This is a normal architecture-comparison limitation.
- The reference 62.64% is selected CV accuracy, not an independent test estimate.
  Compare paired per-question/fold results rather than a new random holdout.
- This is the requested combined three-change experiment. An improvement would not
  identify each change's separate causal contribution.
- High CTC blank occupancy alone is not collapse; the auxiliary ignores blank logits.
- Three historical tests in `test_ctc_calibration.py` already fail on the saved
  Format-30 baseline: two instantiate obsolete tiny input layouts, and one calls
  removed `limu_search.prepare_manifest(folds=..., max_epochs=...)` arguments.
  They are not refactored here. Active-model resume, strict loading, masking,
  equivariance, CTC exact path sums, and multi probability normalization are covered
  by the focused suite.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_hierarchical_head.py tests/test_sequence_pairwise.py tests/test_controlled_retrieval_experiment.py tests/test_ctc_calibration.py -k "not legacy_roundtrip and not calibrated_checkpoint_inference and not distributed_trials" -q -p no:cacheprovider --basetemp artifacts/pytest-shared31-final
```

The exclusions are only the three pre-existing historical failures above. All new
behavioral checks and existing active masking/equivariance checks remain enabled.
