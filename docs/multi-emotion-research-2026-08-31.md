# Improving multi and emotion: architecture-grounded research

Research date: 2026-08-31. Liner scholarly search and its research agent were used
for discovery; recommendations below were checked against primary papers,
conference records, and author repositories. Search-agent summaries are not
treated as evidence. No model changes or new multi/emotion training were made.

## Baseline and objective

The [architecture/objective snapshot](current-model-objective-2026-08-31.md) was
written **before** the paper search. It records the actual format-26 checkpoint,
not the older README description. The model uses frozen InternVideo2 and LIMU-BERT
features, handcrafted skeleton features, separate visual/IMU/skeleton temporal
encoders, and a shared candidate query decoder. Multi already has contextualized
option queries, Deep Sets cardinality prediction, exact-set NLL and 15-set MAP
decoding. Emotion already has question-conditioned candidate embeddings.

We want **overall exact-match QA on unseen subjects**. Improvements in retrieval
mAP, localization IoU, marginal label F1, or calibration do not establish a gain
on that objective. Multi and emotion together comprise 288/682 test questions;
a hypothetical ten-point gain in both contributes about 4.22 overall points if
other categories remain unchanged. This is arithmetic, not a forecast.

## Measured diagnosis

Re-evaluated the selected checkpoint without training, using the original
manifest's subject split. Detailed local output:
`artifacts/models/limu9_search/extension/final/multi_emotion_diagnostic_20260831.json`.
Checkpoint SHA-256:
`fc272b06833479e73c1daa19b1a186aaf56fd819410af7a26c7cbea4990c4f41`.

| Measurement | Training subjects | Validation subjects |
|---|---:|---:|
| Multi exact set | 591/635 = 93.07% | 86/174 = 49.43% |
| Multi cardinality-head argmax | 93.70% | 56.90% |
| Cardinality of the decoded MAP set | 94.02% | 56.32% |
| Same option ranking, oracle answer count | 623/635 = 98.11% | 140/174 = 80.46% |
| Emotion exact answer | 531/635 = 83.62% | 83/174 = 47.70% |

The oracle takes the top *k* existing option logits, with *k* from the gold answer.
It is a diagnostic only, cannot be deployed, and is not an estimate of a future
model's score. It identifies substantial opportunity in choosing the set size.
The cardinality-head argmax and decoded-set size differ because MAP compares
joint probabilities across sizes. Neither metric should be substituted for the other.

Multi validation contains 53 one-answer, 72 two-answer, and 49 three-answer
questions, with 27, 38, and 21 exact answers respectively. There are 53 false
inclusions and 70 missed options in total. The labeled training dataset has only
two four-answer examples; retain this valid answer set, but do not claim robust
validation performance for it when this split contains none.

Both tasks show a substantial generalization gap. This is evidence against
starting with a larger unregularized head, but does not identify whether subject
shift, modality shortcuts, model capacity, or label ambiguity dominates.

Emotion is primarily **action manner**: pace, effort, smoothness and care. All
809 labeled multi recordings also have emotion questions. That supports joint
action/manner supervision within training subjects. Current skeleton features
include per-frame differences but not elapsed-time-normalized derivatives or an
explicit recording-duration input. Fixed 64-bin resampling and normalization may
weaken physical dynamics; their effect has not yet been measured.

## Papers to prioritize

### 1. Learning Action Changes by Measuring Verb-Adverb Textual Relationships — CVPR 2023

**Highest direct task match for emotion.** Moltisanti et al. learn action changes
using text-derived regression targets and frozen video/text backbones. Crucially,
they also evaluate without known test-time actions and without antonym pairs.
The no-action-label variant queries the action vocabulary and maximizes each
adverb's prediction. [Paper](https://arxiv.org/pdf/2303.15086),
[official code, MIT](https://github.com/dmoltisanti/air-cvpr23).

**Our adaptation:** retain candidate CE; add a small manner projection and
auxiliary action-change target from action versus action-plus-adverb text.
Use predicted or marginalized action context during both training and evaluation;
training-only action labels must not become required inputs at inference. The
non-antonym formulation suits our many non-binary manner choices. Test recipe/RGB
to depth/IR transfer rather than assuming the released weights will transfer.

### 2. Video-adverb Retrieval with Compositional Adverb-action Embeddings (ReGaDa) — BMVC 2023

Learns residual-gated action/adverb compositions aligned with action-focused video
embeddings. Its standard retrieval evaluation **supplies the ground-truth action**;
unseen compositions are not the same as unknown test-time actions.
[Paper](https://papers.bmvc2023.org/0581.pdf),
[official code](https://github.com/ExplainableML/ReGaDa),
[GPL-3.0 license](https://github.com/ExplainableML/ReGaDa/blob/main/LICENSE).

**Our adaptation:** compose each manner candidate with a soft predicted action
representation, then feed that query to our existing shared decoder. Use same-action,
different-manner training examples to discourage recognizing only the action.
Keep the final four-way CE. This is an experimental adaptation, not a faithful
reproduction of the published inference setting. Review licensing before reusing
code in our Apache-2.0 project; prefer a separate implementation of paper ideas.

### 3. On Calibration of Modern Neural Networks — ICML 2017

Establishes temperature scaling as a simple confidence-calibration method.
[Paper and proceedings](https://proceedings.mlr.press/v70/guo17a.html).

**Our adaptation:** fit separate positive temperatures for cardinality logits and
option logits **before** constructing the 15-set distribution, using an inner
subject-disjoint calibration split. If needed, test a strongly regularized count
bias. This may alter the relative probability of differently sized sets while
leaving within-size option rankings intact.

Applying one temperature to the final 15 logits cannot change their argmax and
therefore cannot improve exact accuracy by itself. Likewise, plain temperature
scaling of the emotion logits cannot fix its top-1 errors. Our two-factor use is
an adaptation of the paper, not a reported exact-set result. Test it first because
it requires no feature extraction or backbone training; the oracle does not prove
that miscalibration explains the count errors.

### 4. ASM-Loc: Action-aware Segment Modeling for Weakly-Supervised Temporal Action Localization — CVPR 2022

Uses video-level labels with segment-aware attention, dynamic sampling that
increases short-action contribution, pseudo instance supervision and refinement.
[Paper](https://arxiv.org/abs/2203.15187),
[official code/models](https://github.com/boheumd/ASM-Loc).
No root-level license was verified in the repository inspection.

**Our adaptation:** derive candidate-specific temporal evidence from the existing
64-bin encoded memory; aggregate at several segment lengths and expose evidence
extent to the count head. Preserve independent action activations because actions
can overlap. Start without pseudo-boundary training, which adds confirmation-bias
risk. Existing Transformers already model temporal context: the incremental idea
is action-segment evidence and short-action coverage, not merely more attention.
Localization benchmark gains do not imply exact-set QA gains.

### 5. CoLA: Weakly-Supervised Temporal Action Localization with Snippet Contrastive Learning — CVPR 2021

Mines ambiguous snippets and uses contrastive learning to improve their
representations under clip-level supervision.
[Paper](https://arxiv.org/abs/2103.16392),
[official code, MIT](https://github.com/zhang-can/CoLA).

**Our adaptation:** after candidate temporal scores are reliable, compare difficult
windows with confident evidence for the same action. Apply the auxiliary loss to
trainable temporal features while retaining exact-set NLL. Do not mark every window
in a positive clip as positive, or treat an action as globally absent merely because
it was not asked about. Wrong pseudo-snippets can reinforce errors. This is a second
stage after the simpler coverage/count experiments, not a replacement for our decoder.

### 6. What Makes Training Multi-Modal Classification Networks Hard? — CVPR 2020

Wang, Tran and Feiszli show that modalities can overfit at different rates and
introduce Gradient-Blending based on generalization behavior.
[Paper](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_What_Makes_Training_Multi-Modal_Classification_Networks_Hard_CVPR_2020_paper.pdf).

**Our adaptation:** measure visual-only, IMU-only, skeleton-only and fused validation
performance; then test unimodal auxiliary losses and conservative weighting on the
three trainable encoder stacks. Estimate weights using inner training-subject
splits, not the evaluation fold. We already use modality dropout, which does not
establish that modality-specific overfitting is controlled. Extra loss/gradient
passes cost more; start with diagnostics. The observed train/validation gap motivates
this test but does not prove modality imbalance.

### 7. MER-DG: Modality-Entropy Regularization for Multimodal Domain Generalization — ICML 2026

Targets fusion overfitting by preserving per-encoder feature diversity with
variance-floor and decorrelation terms.
[Paper](https://arxiv.org/html/2605.01967v1),
[official code](https://github.com/olivesgatech/MER-DG),
[ICML 2026 listing](https://icml.cc/Downloads/2026).
No root-level license was verified in the repository inspection.

**Our adaptation:** regularize available, pooled outputs of each trainable temporal
encoder, not the frozen cached backbone features. Mask missing streams and avoid
counting many correlated windows from one recording as independent examples.
Compare against existing dropout and a smaller-head baseline. Its RGB/flow/audio
domain-generalization experiments are not direct evidence for our sensor streams
or subject split. This is the most relevant recent regularization candidate found,
but it still needs a controlled local ablation.

### 8. Laban Effort and Shape Analysis of Affective Hand and Arm Movements — ACII 2013

Relates expressive movement to position, velocity, acceleration, jerk and trajectory
curvature. Its value here is the motion representation, not its emotion taxonomy.
[Author-institution publication record](https://research.monash.edu/en/publications/laban-effort-and-shape-analysis-of-affective-hand-and-arm-movemen/).
The institutional abstract was verified; the linked Waterloo PDF could not be
opened through the research tool. No code/checkpoint was verified.

**Our adaptation:** add a small motion-statistics branch with timestamp-aware
velocity/acceleration, robust energy/jerk summaries, pauses and duration. Scale
using training-subject statistics rather than normalizing away each clip's energy.
Skeleton units, frame cadence, dropped frames and confidence must be audited;
uncalibrated pose derivatives must not be described as physical m/s. Preserve the
existing LIMU packed-quality contract. This needs sensor feature augmentation,
but not another InternVideo2 extraction.

## Secondary papers and approaches

- [How Do You Do It? Fine-Grained Action Understanding with Pseudo-Adverbs,
  CVPR 2022](https://arxiv.org/abs/2203.12344) uses adaptive pseudo-adverb labels.
  [Official code](https://github.com/hazeld/PseudoAdverbs) exists, but no root-level
  license was verified. Consider only after a stronger teacher exists, and only
  on distinct recordings from training subjects. Other question categories on
  the same video do not constitute new unlabeled videos. Candidate alternatives
  are not automatically multiple ground-truth adverbs.
- [Gradient Surgery for Multi-Task Learning / PCGrad, NeurIPS 2020](https://papers.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)
  is relevant if category gradients conflict. First measure conflict on the shared
  encoder/decoder. Our trainer performs separate optimizer steps for category
  batches and rotates category order each epoch. PCGrad therefore requires
  collecting task gradients at a common parameter state; it is not a flag on
  the current AdamW step. It is distinct from modality balancing.
- [Balancing Multimodal Domain Generalization via Gradient Modulation and
  Projection, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/39456)
  separates classification and domain-invariance gradients and modulates them.
  More invasive than MER-DG because we do not currently train a domain-invariance
  objective. Subject invariance may also remove manner-related signal if imposed
  indiscriminately. No official implementation was verified in this search.
- [TOGA, 2025 preprint](https://arxiv.org/abs/2506.09445) grounds open-ended video
  answers using pseudo temporal labels and consistency. It does not directly
  solve four-option exact-set cardinality, and instruction-tuning a generative
  VLM is a larger architectural change. Not a first experiment here.

Do not replace exact-set NLL with thresholded multi-label BCE/ASL merely because
those losses improve mAP elsewhere. Do not build fixed A/B/C/D correlation graphs:
letters are candidate positions, not semantic classes. Pairwise set energies may
be tested later, but the count oracle and generalization gap make them lower
priority than count selection and regularization.

## Proposed experiment order

These are recommendations, not experiments already run.

| Order | Experiment | Scope / cost | What would justify keeping it |
|---|---|---|---|
| 1 | Two-factor set calibration, then a smaller regularized count head if needed | Existing logits/features; lowest cost | Better multi exact match on held-out subjects, not merely lower ECE/NLL |
| 2 | Action-conditioned manner queries + text-derived action-change auxiliary objective | Cached video/sensors; small additional text cache/head | Better emotion exact match using predicted context, including same-action manner comparisons |
| 3 | Timestamp-aware motion-statistics branch | Regenerate small sensor features; retain video cache | Emotion gain survives modality and pace-group ablations |
| 4 | Candidate temporal evidence and segment coverage for cardinality | Existing temporal memory | Fewer missed actions/count errors without excessive false inclusions |
| 5 | MER-DG-style feature regularization or modality auxiliary losses | Shared-head retraining | Gains on both target categories without erasing overall gains elsewhere |
| 6 | CoLA-style hard-window objective / PCGrad | Additional mining or gradient computation | Residual errors support the mechanism; improvement repeats across splits |

For count evidence, use absolute per-option activation/coverage and sorted or
permutation-invariant summaries of evidence confidence, not attention entropy alone:
softmax attention sums to one even when an action is absent. The current count head
already sees option logits, so adding them again is not a new contribution.

For action conditioning, use training QA positives or predictions to establish
action semantics; never parse action names from dataset paths as model inputs.
Use predicted context at inference and during realistic validation. If several
actions occur, retain a soft set/mixture instead of forcing one verb. Candidate
manner descriptions may express pace, energy and regularity, but remain hypotheses,
not new labels. Do not merge synonyms when the benchmark distinguishes them.

## Evaluation guardrails

Use a small predeclared ablation matrix and identical feature/checkpoint provenance.
The present validation subjects have already been used for extensive model selection.
Further tuning on them is development evidence, not an unbiased test estimate.
For stronger confirmation, retrain each comparison within several subject-disjoint
outer folds, with calibration and tuning inside the training subjects. A checkpoint
trained on a new fold's test subjects cannot be reused for that fold.

Keep all questions for a recording together; count uncertainty by subject/recording,
not independent QA rows. Only four subjects are in the current validation partition,
so subject bootstrap intervals themselves have limited resolution. Report overall
and category exact match, count confusion, membership accuracy with oracle count,
false inclusions/misses, semantic manner groups, per-subject results, and missing
modality behavior. Use option permutation and modality ablations. Preserve timestamps
and speed information: arbitrary speed augmentation need not preserve a manner label.

Select final changes on overall exact match while showing both target categories.
No leaderboard submissions, external dataset downloads, model substitutions, or
automatic multi/emotion training were performed during this research.

## Search quality and previous experiment

Primary-source checking corrected several Liner-agent claims: AIR code is MIT;
ReGaDa code is GPL-3.0; ReGaDa's standard test setting supplies the action label.
Unsupported venue updates, generic transfer guarantees, and suggested projects
without verified relevance were excluded. A retrieved method is not evidence of
a CUHK-X gain. Recent searches included 2025–2026 work; older papers remain high
priority where their task and supervision match ours more closely.

The previously running sequence ablation completed separately: both control and
added order-CE variants selected 7/69 validation exact answers versus the parent's
6/69. The new loss did **not** beat its matched control. Neither was promoted.
Existing checkpoints and model defaults remain unchanged; all 92 tests passed.
