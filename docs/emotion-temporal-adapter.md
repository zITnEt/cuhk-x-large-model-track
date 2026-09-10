# Emotion temporal-memory experiment

Implemented on `codex/category-conditioned-query-adapters`, building on `f355e0c`.

Motivation: Pang et al., *Further Understanding Videos through Adverbs*, AAAI
2020, Table 5 reports BA mAP 28.1 for BAUN versus 26.0 without STSM, and hit@5
77.9 versus 74.6. These results support testing temporal processing for manner
recognition; this small adapter is our adaptation, not a reproduction of BAUN.
Source: https://ojs.aaai.org/index.php/AAAI/article/download/6855/6709

## Architecture

On emotion calls only, adapt each of the ten memory sequences once, before the
first query decoder block. Reuse the adapted memories in both decoder blocks.
One module shares parameters across streams, which retain their native 32/64
time steps. Inputs are the existing projected memories with positions, modality
embeddings and embedding dropout already applied. No caches are re-extracted.

`Linear(256,64) -> Conv1d(64,64,k=3,dilation=1) -> GELU ->
Conv1d(64,64,k=3,dilation=2) -> GELU -> Linear(64,256)`

Add this correction to the original memory. The output projection starts at
zero, preserving baseline outputs. Initialization also preserves the parent's
RNG stream and existing parameters under the same seed. The convolutions are
bidirectional, with a seven-token receptive field, suitable for complete clips.
Their physical duration varies with each stream's sampling and recording length.

Token validity is `weight > 0`. Invalid inputs are zeroed before projection,
after projection, after each convolution/GELU, and after the residual. This
prevents masked values and bias activations at invalid positions from leaking
through subsequent layers. Fractional IMU relevance still weights attention
values in the existing decoder; it is not applied a second time here.

## Controls and training

The model config and `_fit_shared_categories` hyperparameter dictionary accept:

| `emotion_memory_adapter` | Behavior | Added parameters at width 256 |
|---|---|---:|
| `temporal` (default) | Two temporal convolutions | 57,792 |
| `none` | Previous branch baseline | 0 |
| `framewise` | Conv1d(64,192,1), GELU, Conv1d(192,64,1), GELU | 57,920 |

The framewise control has 128 more parameters but never mixes time steps. Both
adapters use the same 256-to-64 input and 64-to-256 output projections.
Default model total: 6,946,201 parameters. All new parameters enter the existing
shared optimizer group at the classification/shared learning rate. They receive
gradients only from emotion calls. Other categories do not execute the adapter,
though joint training can still affect their shared decoder parameters.

Example model construction:

```python
model = SharedCategoryMISTHead(512, 6, emotion_memory_adapter="temporal")
# For the existing training function's hyperparameter dictionary:
hyperparameters["emotion_memory_adapter"] = "temporal"
```

Keep the same subject split, seeds, schedule and losses across the three modes.
Emotion still uses its ordinary candidate cross-entropy and delta scorer. No
Multi predictions, action labels, auxiliary regression or new data are required.
Historical branch-locked full-refit scripts remain historical runners.

Saved configs record the mode. Inference loading of checkpoints without this
field explicitly selects `none`; no missing weights are silently initialized.
Strict state loading prevents resuming a checkpoint into a different adapter
mode. Use fresh runs for the comparisons.

## Verification

Tests cover zero-initialized identity and RNG preservation, parameter counts,
seven-token temporal support versus a framewise control, NaN-filled masked inputs,
fully absent streams, finite gradients, emotion-only routing, native timeline
lengths, option permutation equivariance, and all three checkpoint modes.
The existing hierarchical, Multi and delta-scorer regression tests also run.
All 55 focused tests passed on CPU, including the all-category training/export
smoke test. Ruff checks on new modules and affected decoder/tests and Git
whitespace checks pass. The GPU suite hit CUDA out-of-memory during the training
smoke test, so GPU execution of the full suite remains unverified. No dataset
training or accuracy comparison has been performed.
