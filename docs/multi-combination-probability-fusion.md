# Multi prediction through Combination and Multi queries

Branch: `codex/multi-combination-probability-fusion`

Parent: `codex/category-conditioned-query-adapters` at `108c307`.

For every Multi question, encode the usual four individual option queries and
15 additional descriptions in this order:

`A, B, C, D, AB, AC, AD, BC, BD, CD, ABC, ABD, ACD, BCD, ABCD`.

Each set description joins its options' full action text. It is encoded with
the same question-first, three-prompt ensemble as ordinary Combination answers.
The three text embeddings are individually normalized, averaged, and normalized
again to produce one query per set. No averaging of individual option embeddings
is used to create set queries.

Set-query encoding preserves the full text with dynamic padding. The parent text
encoder's 40-token default would truncate 5,818 of 36,405 training prompts
(the longest is 51 tokens). Individual option queries keep their existing encoding.

The four queries run with category `multi` through the original membership and
cardinality heads, producing the original normalized distribution over 15 sets.
The 15 queries run with category `combination`, including that category's
embedding, FiLM parameters, residual adapter, and shared Combination scorer.
Softmax over its 15 logits produces the second distribution.

```
P_new(S) = 0.3 * softmax(combination_logits)[S] + 0.7 * P_old_multi(S)
prediction = argmax_S P_new(S)
training_loss = -log(P_new(gold_set))
```

The fixed arithmetic mixture is evaluated with `logaddexp` for stability. Multi
training updates both routes. The existing Combination task also continues to
train the same Combination scorer. No new trainable parameters are introduced;
Multi requires an additional decoder pass with 15 queries.

## Features

Fresh feature generation populates `multi_text` with these 15 embeddings. Existing
parent caches contain zeros and are rejected when fusion is used. Upgrade an
existing train or test NPZ without re-encoding video or sensors:

```powershell
python scripts/prepare_multi_combination_queries.py --features parent_features.npz --questions training_qa.csv --output fusion_features.npz
```

Run separately with `test_qa.csv` for test features. The command requires the
existing InternVideo2 text-tower dependencies/weights. It copies other arrays
through a streaming archive writer and leaves the input archive intact. Point
training and submission feature arguments/manifests at the new archive.

## Model and evaluation interface

`forward_multi` remains the original four-query component. Call
`forward_multi_distribution(..., multi_text=...)` for final predictions. Its tuple
contains fused set log probabilities, original option logits, original cardinality
logits, and Combination logits. The training, R-Drop, validation, diagnostics,
standard submission, and graph submission paths use this final distribution.

Fold ensembling averages each fold's fused set probabilities. Cardinality accuracy
uses the size of the winning fused set, while the original cardinality head's
probabilities remain separately available in diagnostics. Diagnostics include both
component distributions so the 0.3/0.7 fusion can be verified per example.

Checkpoint architecture stores `multi_probability_fusion=combination_03_multi_07_v1`.
Loading a parent checkpoint without this field explicitly preserves its old behavior.
To evaluate the new mixture using parent weights, construct the new head and load
the parent state dictionary; parameter names and dimensions are unchanged.
The previous two-temperature calibration workflow is rejected for the fused model
because it does not optimize the full mixture.

No full experiment has been trained or scored as part of implementation.
