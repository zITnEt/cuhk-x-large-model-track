# Controlled Sequence objective experiment

The verification below records change 1 at commit `c155390`. Change 2, requested
subsequently, makes cross-attention independent across all ten streams. Therefore
the architecture/parameter-count invariance statements below apply to change 1
only. See `independent-stream-cross-attention.md` for the current architecture.

Parent: `codex/multi-combination-probability-fusion` at `e8457a504217d4d9cb967745bf8e8bd5e61ef193`.
Child: `experiment/multi-combination-fusion-sequence-ctc025-permutation`.
Historical reference: `experiment/sequence-ctc025-permutation-category-crossattn`
at `af4284b2049fd915a01c73c3d606ed20be88a7a7`.

Both implementations were inspected before editing. The parent used
`CTC + lambda_pair * expected_timestamp_pairwise_BCE` in
`stage2_head._fit_shared_categories`. The historical objective uses the same
CTC scorer plus 24-way permutation CE and permutation-marginalized pairwise BCE.
Only the loss-related logic was manually transplanted.

The new objective is implemented in `stage2_head.compute_sequence_loss`:

```python
return 0.25 * ctc_loss + permutation_loss + pairwise_weight * pairwise_loss
```

The CTC training branch computes:

```python
ctc_loss = sequence_ctc_loss(window_scores, expected)
permutation_scores = sequence_ctc_permutation_scores(window_scores)
permutation_loss = torch.nn.functional.cross_entropy(permutation_scores, expected)
pairwise_loss = sequence_pairwise_loss(permutation_scores, expected)
loss = compute_sequence_loss(ctc_loss, permutation_loss, pairwise_loss, pairwise_weight)
```

The pairwise loss matches the historical function's syntax tree exactly:

```python
pair_matrix = torch.as_tensor(
    SEQUENCE_PAIRWISE_TARGETS,
    device=permutation_scores.device,
    dtype=permutation_scores.dtype,
)
order_probabilities = torch.softmax(permutation_scores, dim=1)
pair_probabilities = order_probabilities @ pair_matrix
pair_targets = pair_matrix[target_indices.to(permutation_scores.device)]
eps = 1e-6
return torch.nn.functional.binary_cross_entropy(
    pair_probabilities.clamp(eps, 1.0 - eps), pair_targets,
)
```

The six matrix columns remain AB, AC, AD, BC, BD, CD (left before right).
CTC validation pairwise accuracy thresholds these marginals with `> 0.5`.
The old timestamp accuracy helper is retained only for existing non-CTC paths.
The configured `sequence_pairwise_loss_weight` remains authoritative.

With the existing `training_statistics=True` runner option, each epoch's Sequence
statistics contain raw and weighted CTC, permutation and pairwise losses, their
three coefficients, total Sequence loss, and objective string
`ctc025_plus_permutation_ce_plus_marginalized_pairwise_bce`.
Checkpoint and resume metadata identify the objective; resume rejects an older
objective to prevent accidentally mixing experiments.

## Scope and verification

- Architecture, encoders, input features, optimizers and learning-rate groups are unchanged.
- No parameters were added or removed. The actual Trial-8 parent checkpoint loads
  strictly with identical configuration: 6,946,201 trainable model parameters.
- `hierarchical_head.py` and `sequence_ctc.py` are unchanged from the parent.
- Inference continues to score all 24 permutations and choose their argmax.
- Multi remains `0.7 * P_old_multi + 0.3 * P_combination`; its loss and features
  are unchanged. Existing fusion, routing and gradient tests pass.
- Tests verify 7.7 for the requested scalar example, CE and pairwise gradients
  through CTC scores to timestep logits, matrix shape, relabeling invariance,
  historical pairwise equivalence, exhaustive CTC path sums and blank gaps.
- Current hierarchical integration tests cover synthetic training, component
  diagnostics, checkpoint export, deterministic resume and old-objective rejection.
- Test run: 45 passed, 4 failed across `test_sequence_pairwise.py`,
  `test_hierarchical_head.py`, `test_multi_combination_fusion.py`,
  `test_ctc_calibration.py`, and `test_sequence_experiment.py`.
  All four failures reproduce on the parent: three obsolete model fixtures use
  unsupported dimensions/modalities, and one uses the removed `folds` argument
  to `prepare_manifest`. They are outside this Sequence-loss change.
- `git diff --check` passes. No experiment training has been started; only small
  synthetic test fixtures ran.

Modified files: `src/cuhkx/stage2_head.py` implements the objective, diagnostics,
accuracy and resume metadata; `tests/test_sequence_pairwise.py` verifies the loss
and historical/scope parity; `tests/test_hierarchical_head.py` updates integration
expectations and verifies diagnostics/resume; this document records the experiment.
