# Single Choice Delta Option Scorers

Parent commit: `84cd8c800f8672c81fd245e6d34edba2526e4441` (experiment/joint-set-cardinality)

## Architecture Overview

Replaces the previous single-choice scorer architecture (an MLP with sizes 256 -> 64 -> 1) with a new delta-aware option scorer for the four single-choice categories (`single`, `emotion`, `combination`, `object_interaction`).

The multi-choice formulation, sequence models, and shared 10-stream retrieval layers remain completely architecturally unchanged.

### Delta Features
For each candidate:
- `q_initial` = candidate representation after text projection and shared modality embeddings, but *before* being processed by the hierarchical blocks.
- `q_final` = final normalized candidate representation produced by the decoder blocks.
- `q_initial_norm` = `final_norm(q_initial)`
- `delta_q` = `q_final - q_initial_norm`

The final classification features are constructed by strict concatenation in the following order:
`scorer_features = concat([q_final, delta_q, q_final * delta_q])`

### Option Scorer Layer Sizes
Because `q_final`, `delta_q`, and the element-wise product `q_final * delta_q` each have dimension 256, the concatenated feature has dimension 768.

The classification scorer consists of:
`LayerNorm(768) -> Linear(768, 128) -> GELU -> Dropout(0.1) -> Linear(128, 1)`

## Initialization
The model parameters are initialized from scratch (fresh initialization). We do not load any checkpoints. The training run will run for exactly 150 epochs using the same stored hyperparameters as the parent configuration.

## Output Diagnostics
In order to deeply understand option behavior, during training evaluation we compute and output the following metrics for the single-choice categories, stored in `delta_diagnostics.json`:
- `mean_q_initial_norm`: Mean $L_2$ norm of `q_initial_norm`.
- `mean_q_final_norm`: Mean $L_2$ norm of `q_final`.
- `mean_delta_q_norm`: Mean $L_2$ norm of `delta_q`.
- `mean_ratio_delta_final`: Mean of `||delta_q|| / max(||q_final||, 1e-8)`.
- `mean_cosine_similarity`: Mean cosine similarity between `q_initial_norm` and `q_final`.
- `mean_correct_delta_norm`: Mean delta norm for the target (correct) options.
- `mean_incorrect_delta_norm`: Mean delta norm for the non-target (incorrect) options.
