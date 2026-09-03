# Applying Learning Action Changes to our emotion model

The auxiliary loss is now implemented as an opt-in training path. See
[`action-change-training.md`](action-change-training.md) for cache preparation,
training commands, controls and resume support. The selected checkpoint and
default trainer are unchanged. `examples/action_change_auxiliary.py` now imports
the production loss. The design rationale below describes this first adaptation.

## Why this paper is relevant, and where its priority ends

Our objective is overall exact-match QA on unseen subjects. Emotion is a single
candidate answer, primarily about mann
er, pace and effort. Its training accuracy
is 83.62%, but held-out accuracy is 47.70%. The current frozen InternVideo2 and
LIMU features feed trainable temporal encoders and a shared candidate decoder;
emotion uses a scalar scorer with cross-entropy. We already supply question and
manner prompts. Merely adding the word “slowly” to a prompt is not this paper's
new contribution to our model.

The paper studies action manner with frozen video/text backbones and action-query
attention, making it a close conceptual fit. It derives scalar regression targets
from text relationships and includes a variant without antonym pairs. However,
regression does not consistently outperform CE: on AIR without supplied test
actions, Table 3 gives weighted mAP 0.578 for CLS versus 0.520 for REG. With
supplied actions and no antonyms, Table 4 gives 0.606 versus 0.667. These are
different settings, and neither measures our four-option exact accuracy.
[Paper, Tables 3–4](https://arxiv.org/pdf/2303.15086).

Prioritize this as an **emotion-specific supervision experiment**, not as a
proven cure for overfitting or a direct solution for multi's count errors. The
negative R-Drop continuation pilot does not establish that this alternative will
work. Smaller models and regularization from initial training remain relevant.

## Target construction

Without antonyms, the reference sentence is the action alone. For action `v`
and correct manner `a`, compute a distance between the embeddings of `v a` and
`v`, then scale it by verb/adverb cosine similarity. Regress the correct adverb
output toward this scalar and other outputs toward zero.
[Paper, Section 3](https://arxiv.org/pdf/2303.15086).

The authors' code defaults to **absolute cosine**, although printed Equation 2
uses signed cosine. Our example follows that implementation detail:

`delta(v,a) = ||g(v a) - g(v)||_2 * abs(cos(g(v), g(a)))`.

Their regression is on scalar scores, not on a 512-dimensional text difference
vector. The authors' model uses a fixed adverb vocabulary; our candidate-scoring
auxiliary is an adaptation that can handle the offered text choices.
[Official target code](https://github.com/dmoltisanti/air-cvpr23/blob/main/text_encoder.py),
[official model](https://github.com/dmoltisanti/air-cvpr23/blob/main/model.py).

## Smallest useful experiment in this repository

Use text-derived targets **only as additional training supervision**. Keep
ordinary emotion CE and inference unchanged. This tests the auxiliary target
without first implementing the paper's action-conditioned attention/inference.
It is deliberately not a full reproduction of the paper.

1. Join emotion and multi training questions by exact recording identity. Our
   809 emotion recordings also have multi questions. All emotion questions use
   the same generic wording, so there is no explicit action in the question.
   Initially use only clips whose multi answer contains one positive action:
   **259 of the 635 emotion training rows** on the selected split. Keep CE on
   all 635. Multiple actions plus one clip-level manner label do not establish
   that every action has that manner; do not expand them into hard pair labels.
2. Obtain the action phrase from the positive multi option text, and manner
   from the correct emotion option text. Use labels only on training subjects.
   Paths are join keys, never semantic model inputs. Preserve action phrases
   such as “combing hair”; do not reduce everything to an ambiguous bare verb.
3. Cache text embeddings for the action, manner, and composed phrase. For
   example, use consistent minimal phrases such as `walking`, `slowly`,
   `walking slowly`. Normalize casing/whitespace; do not merge distinct answer
   words. Avoid putting the QA instruction boilerplate into these distances.
4. Reuse the frozen InternVideo2 text encoder's `_encode_text_batch` in
   `src/cuhkx/stage2.py`. That function returns normalized embeddings. Reusing
   them is our adaptation, not the paper's exact S3D feature scale. No video,
   IMU or skeleton re-extraction is needed. Do not subtract two existing generic
   emotion candidate embeddings and assume that implements this formula.
5. Save an auxiliary cache keyed by QA id, with eligibility and scalar delta;
   record the training split, encoder revision, prompt policy, normalization and
   hashes. Measure zero values and distribution quantiles. If scaling is needed,
   divide by a positive training-only median and save it. Do not unit-normalize
   each difference vector: that would erase the magnitude being supervised.
6. Create a **separate `Linear(256, 1)` regression head: 257 parameters**. Apply
   it to the same candidate representations used by the existing emotion scorer.
   Its outputs are raw scalar scores; do not apply softmax. Keep the CE scorer
   separate so regression does not directly constrain the CE logit scale.

The helper is standalone and can be checked with:

```powershell
.\.venv\Scripts\python.exe examples/action_change_auxiliary.py
```

Its checks cover option permutation, masks, frozen targets and finite gradients
reaching both the regressor and candidate representations. They do not establish
any accuracy gain on real data.

## Training hook

The insertion point is the emotion branch in `_fit_shared_categories`, inside
`src/cuhkx/stage2_head.py`. `_encode` returns the final candidate representations;
the existing `forward_classification` only applies the category scorer to them.
Use one encoding pass rather than calling both functions redundantly.

The following sketch explains the logic now integrated into the opt-in trainer.
`batch_delta` and `eligible` come from the new, id-aligned cache. Use the documented
CLI rather than copying the sketch into the trainer a second time. An external
auxiliary head avoids changing the inference model architecture.

```python
# Create before training, include these parameters in the optimizer.
change_scorer = torch.nn.Linear(256, 1).to(device)
optimizer.add_param_group({
    "params": change_scorer.parameters(),
    "lr": hyperparameters["classification_learning_rate"],
})

# In an emotion batch: reuse the normal training modality mask.
_, query, _ = model._encode(video_batch, text_batch, training_modality_mask)
logits = model.classification_scorers["emotion"](query).squeeze(-1)
loss = F.cross_entropy(logits.masked_fill(~option_mask, -torch.inf), gold)

if eligible.any() and action_change_weight > 0:
    predicted_change = change_scorer(query[eligible]).squeeze(-1)
    aux = candidate_regression_loss(
        predicted_change, gold[eligible], batch_delta[eligible], option_mask[eligible]
    )
    # Normalize contribution across the complete batch, including ineligible rows.
    loss = loss + action_change_weight * eligible.float().mean() * aux

loss.backward()
# Existing clipping and optimizer.step follow; include auxiliary parameters in clipping.
```

Use the existing CE calculation for all other categories. Start with R-Drop off
to isolate this treatment. For the zero-weight control create the same auxiliary
module before resetting/shuffling random streams, so parameter initialization
does not inadvertently change the control's dropout or batch sequence.

`action_change_weight` is a hyperparameter; 0 versus 0.1 is a reasonable small
initial comparison after a training-only target scale is fixed, not a published
or validated optimum. A fixed-delta=1 auxiliary control tests whether any benefit
comes from the text relationships rather than simply adding another objective.

The training runner saves the auxiliary head, target-cache provenance,
loss weight, optimizer and RNG state in the experiment's resume state. Default
inference may discard the auxiliary head and keep the existing format-26 shared
model loader. Do not weaken strict checkpoint loading or rewrite old source-hash
manifests to make the experiment resume as an old run.

## If the small experiment works

The fuller adaptation should explicitly condition temporal evidence on actions.
The paper handles unknown actions by querying the action vocabulary and taking
each adverb's maximum score. A soft mixture based on our predicted action
evidence would be an alternative of our own, not the published procedure.
[Paper, inference formulation](https://arxiv.org/pdf/2303.15086).

There is currently no helper that magically supplies `predicted_action_context`:
it needs implementation and evaluation. Our multi head scores four contextual
options; its raw scores are not automatically comparable over an arbitrary global
action vocabulary. Start with available paired multi candidates where the dataset
permits their use, or build and validate a training-derived vocabulary scorer.
Never select the true action from held-out answers. If using predicted context,
use it at training and evaluation, and make training context predictions out of
fold when relying on a separately trained teacher.

## Decision rule and failure checks

Train matched heads from the start and compare zero-weight, fixed-target and
text-target versions. Keep all questions from a recording in the same subject
fold. The current four validation subjects have already been used for tuning;
an independent claim requires properly retrained subject-disjoint outer folds.
Select a common checkpoint by overall exact QA accuracy and report emotion
exactness, multi exactness, per-subject scores and manner groups. Do not select
the best epoch separately for each category or replace exact accuracy with mAP.

Check that delta varies sensibly across actions and manners before GPU training.
For example, compare slowly/quickly across several actions without presuming that
text distance itself is measured physical speed. Add a text-only or mismatched-video
diagnostic to detect label/co-occurrence shortcuts. Generic emotional descriptions
such as “calmly” may not correspond to a distinctive visible action change. Missing
duration/speed information in the current cache is not recovered by an auxiliary
loss. A positive result must exceed the matched controls on unseen subjects.
