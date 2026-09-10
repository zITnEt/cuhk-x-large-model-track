# Category-conditioned queries and residual adapters

Parent: `experiment/joint-set-cardinality` at `0820c5d`.
Child: `codex/category-conditioned-query-adapters`.

Both decoder blocks now modulate normalized cross-attention queries with
`(1 + gamma[category]) * q + beta[category]`. Each block has its own learned
per-category vectors, shared across its streams, candidates and time positions.
Gamma and beta start at zero. Memory projections and the existing category-aware
fusion retain their original behavior; fusion uses the unmodulated normalized query.

After the second decoder block's FFN residual, before final normalization, the
selected category adds `adapter(query)` to the query. Every category has its own
`LayerNorm -> Linear(256, 32) -> GELU -> Linear(32, 256)` adapter at the default
width. The same adapter processes all candidate/time positions. Its final weight
and bias start at zero. Reduced-width test models use their configured hidden
width with the same 32-dimensional bottleneck. No adapter dropout is added.

The default six-category, two-block model adds 6,144 query-modulation parameters
and 103,104 adapter parameters: 109,248 total (6,888,409 trainable parameters,
up from this parent's 6,779,161 with its default delta single-choice scorer).
Initialization preserves all parent parameter values and the parent's RNG stream
under a matching seed. The first backward pass trains the adapter output layer;
the earlier adapter layers receive gradients once its output weight is nonzero.

New model configs store `decoder_adaptation="category_film_adapter_v1"`.
`decoder_adaptation="none"` constructs the parent architecture for ablations.
The saved-head loader treats a missing marker as `none`, so old inference
checkpoints still load strictly. Old states cannot be resumed directly into the
new architecture: strict state loading rejects missing adaptation parameters.
The standard `stage2_head` training path enables both features. They enter the optimizer's
shared decoder group at the classification/shared learning rate, including the
category-specific adapters. There are no changes to losses or the training schedule.
The historical `train_joint_set_cardinality.py` and
`train_single_delta_option_scorers.py` refit scripts remain locked to their
original branch/provenance and are not runners for this new experiment.

This branch contains implementation and synthetic verification only; it does
not establish an accuracy improvement or run model training.

## Verification

45 tests passed across `test_category_decoder_adaptation.py`,
`test_hierarchical_head.py`, `test_joint_multi.py`, and
`test_single_delta_option_scorers.py`. These cover initialization equivalence,
category selection, the query affine equation, adapter placement and gradients,
candidate permutation equivariance, native-stream masking, full-width model
backpropagation, and old/new saved-head loading. Ruff checks on the decoder and
affected tests and `git diff --check` pass.

An extended run including `test_ctc_calibration.py`,
`test_single_answer_scorers.py`, and `test_vjepa_feature_sharing.py` produced
52 passes and 12 failures. All 12 failures also reproduce on the unchanged parent:
those tests assume older input contracts, scorer defaults or removed APIs.
