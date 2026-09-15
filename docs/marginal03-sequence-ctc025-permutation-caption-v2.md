# Marginal03 + Sequence CTC025/permutation + caption-v2

Parent branch: `codex/joint-cardinality-marginal03-5fold`  
Parent HEAD: `ae7fec568ae309c5500652ed4caeb9e2266492d1`  
Sequence-loss reference: `experiment/sequence-ctc025-permutation-category-crossattn`  
Reference HEAD: `af4284b2049fd915a01c73c3d606ed20be88a7a7`  
Child branch: `codex/joint-cardinality-marginal03-sequence-ctc025-permutation`

Only the Sequence training objective is transplanted from the reference branch:

```text
L_sequence =
    0.25 * CTC
    + 1.0 * permutation_CE
    + 0.1 * marginalized_pairwise_BCE
```

Permutation CE uses the canonical 24 scores returned by
`sequence_ctc_permutation_scores`. Pairwise probabilities are marginals of the
same softmax distribution over those scores and use `SEQUENCE_PAIRWISE_TARGETS`.
Inference remains argmax over those same canonical 24 CTC permutation scores.

The parent Multi objective and inference are unchanged:

```text
L_multi = exact_set_NLL + 0.3 * final_joint_marginal_cardinality_NLL
```

The cardinality marginal is still computed from the final normalized 15-set
distribution. The decoder, scorers, V-JEPA propagation, sensor paths, fusion,
and all trainable parameters remain parent-exact. No source checkpoint is used;
each fold starts from fresh initialization.

## Calculated text queries

This child uses the better calculated queries generated on 2026-09-14:
`caption_ensemble_v2`. The audited catalog contained 3,119 distinct
category/candidate entries and no truncated prompts. Its local generated
`queries.json` SHA-256 was
`a68c2c40f1588144883827500a42be4f69cc463013286f426e75847ffb3c3a48`.

`scripts/preprocess_caption_features.py` replaces only the parent archive's
`text` member and preserves every other member with CRC verification. The CV
runner requires `text_prompt_version=caption_ensemble_v2`, the complete-token
policy, and `text_source_archive_sha256` equal to the parent Trial-36 archive.
This prevents old-query features from being used accidentally.

## Fixed training protocol

The experiment retains all 4,087 questions, five subject-disjoint folds made
with seed 42, recording-disjoint train/validation partitions, fold model seeds
42 through 46, Trial-36 learning rates and regularization, batch size 16, AdamW,
constant learning rates, float32, gradient clipping at 1.0, and 200 epochs per
fold. It saves resumable optimizer/RNG state, best and final checkpoints, and OOF
predictions. There is no hyperparameter search.

Use a new output directory; do not point this runner at either source
experiment. Every manifest and resume checkpoint records the Sequence objective,
all three coefficients, the prompt version, feature hash, and source provenance.
