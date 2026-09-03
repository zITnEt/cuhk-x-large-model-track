# Current model and objective — recorded before literature search

Checked on 2026-08-31 against source, feature metadata, labeled training CSV, and
`artifacts/models/limu9_search/extension/final/final_200e.pt` (format 26).
This is the research baseline; proposed experiments are not installed architecture.

## Objective and evaluation

Improve CUHK-X Large Model Track overall exact-match multiple-choice QA accuracy.
Multi answers require the complete correct letter set, with no partial credit;
emotion requires the correct single candidate. Preserve performance on other tasks.
Use subject-disjoint validation, keep all questions about a recording in one split,
and never train on or manually label test questions. Reproducibility and practical
inference matter. Local GPU: RTX 4060 Laptop, 8 GB. Dataset/media remain private.

The checkpoint has 63.9821% overall validation accuracy on 894 questions.
Multi: 86/174 = 49.4253% exact; cardinality-head argmax accuracy 56.8966%.
Emotion: 83/174 = 47.7011% exact. Each has 809 labeled training questions.
Test metadata: multi 144, emotion 144, total 682; together 42.2287% of questions.
Improving each category by 10 percentage points would contribute about 4.22 overall
points if the same gains held on test and other categories stayed unchanged.
These are validation results, not leaderboard results.

## Architecture of the selected, scored checkpoint

- Frozen InternVideo2 Stage 2 1B video/text backbone; four-frame local windows,
  64 windows per available visual stream, 512-dimensional cached embeddings.
- Visual streams: Depth, Depth_Color, IR, Thermal. Do not assume RGB face crops,
  speech, or audio are available inputs to this checkpoint.
- IMU: frozen original LIMU-BERT UCI encoder for acceleration/gyro, 72-dimensional
  contextual embeddings for each of five devices. Three magnetic channels enter
  a learned residual. Query-conditioned device fusion includes coverage/gap
  quality and feeds a distinct IMU temporal encoder. Packed features are not
  globally L2-normalized like ordinary video/skeleton embeddings.
- Skeleton: handcrafted 17-joint Human3.6M-order root-centered, body-scaled pose,
  frame differences, bone vectors and confidence, resampled to 64 bins. Not a
  pretrained skeleton foundation model. Frame differences are not divided by
  elapsed seconds; recording duration is not supplied explicitly to this head.
- Four visual streams share a projection and three-layer temporal Transformer,
  applied independently per stream. IMU and skeleton have separate projections
  and separate three-layer temporal Transformers. No encoder cross-modal attention.
- Each temporal stack: hidden width 256, four attention heads, FFN width 1024,
  dropout 0.1. Sinusoidal temporal positions and modality embeddings.
- One shared two-layer answer-query decoder: candidate self-attention and
  full-timeline cross-attention over concatenated modality memories.
  Categories jointly train the same encoders and decoder. Missing streams are
  masked; LIMU quality also weights decoder attention. Modality dropout is 0.15.
- Emotion: question-first candidate prompt ensemble, shared decoder, emotion
  scalar scorer, masked cross-entropy. It is not a conventional facial-emotion head.
- Multi: four candidate queries and scalar option logits; Deep Sets mean/max
  aggregation of visual updates plus option logits predicts cardinality 1–4.
  `P(S) = P(|S|) softmax_{sets of size |S|}(sum of option logits in S)`.
  Train exact-set NLL; decode MAP over all 15 nonempty sets. No independent
  thresholds, sorted-letter features, or explicit pairwise terms in the final
  set energy. Option representations already interact in decoder self-attention.
- Sequence: full window/action scores, one-sided Drop-DTW for 24 permutations,
  gold-order alignment plus clustering loss and synchronized reversal augmentation.
  A separate sequence-only ablation has now completed; see the reconciliation
  below. It does not replace the checkpoint above or change shared model defaults.

## Data observations shaping the research

- Emotion candidates chiefly describe action manner/pace/effort/attention, not
  basic facial emotions. Search action-adverb recognition and bodily expression.
- All 809 multi recordings also have emotion questions: action and manner can
  potentially share recording-level supervision, strictly within training subjects.
- Multi training cardinalities: 312 one-answer, 298 two-answer, 197 three-answer,
  two four-answer rows. Do not infer absent actions from arbitrary decoy options.
- Current fixed-bin timelines and normalization may weaken absolute speed/energy
  cues; that is a hypothesis to test, not a demonstrated cause of emotion errors.
- Current multi output energy is additive within cardinality despite contextual
  queries. Cardinality versus membership versus temporal coverage needs diagnosis.

## Source anchors

`src/cuhkx/stage2_head.py`: SharedCategoryMISTHead, _multi_set_log_probabilities,
_fit_shared_categories, _normalized_feature_tensor.
`src/cuhkx/stage2.py`: encode_options, single_choice_option_prompts.
`src/cuhkx/sensor_fusion.py`: LimuSensorProjection, MagneticResidualAdapter.
`src/cuhkx/sensors.py`: encode_skeleton.
`docs/competition.md`: locally recorded competition objective and constraints.

Do not use the README's older format-25/handcrafted-IMU wording in place of the
format-26 checkpoint and active LIMU implementation when evaluating papers.

## Reconciliation before sequence/multi research

Rechecked on 2026-08-31. Distinguish the current implemented design from the
selected checkpoint whose scores appear above:

- The newer implemented IMU path is **original pretrained LIMU-BERT base_v1
  (UCI by default) plus all remaining numeric IMU fields**, not a newly pretrained
  nine-channel Transformer. Six acceleration/gyro channels still enter the frozen
  encoder. Magnetic, sine/cosine Euler, normalized sign-continuous quaternion,
  temperature, battery, height and pressure form 17 auxiliary values with 11
  availability fields. A zero-initialized Linear(28,72) residual augments the
  72 pretrained features before LayerNorm and a 72 -> 128 -> 256 projection.
  The five devices retain query/quality-aware fusion. This path requires a new
  feature archive and downstream training; its status file reports only two
  real-recording probe archives, no full archives or training. The selected
  checkpoint remains on the earlier magnetic-only residual.
- The separate sequence continuation compared gold-order alignment against
  gold-order alignment plus CE over all 24 permutation scores, changing only
  the existing sequence scoring modules. Both selected arms obtained **7/69
  validation exact (10.14%)**, versus the parent's **6/69 (8.70%)**. There is
  no exact-match advantage for the order-contrastive treatment over its control.
  Parent training sequence exactness is **16/239 (6.69%)**; the problem differs
  from multi's high-training-accuracy generalization gap.
- The R-Drop continuation pilot did not beat the parent; both arms retained
  epoch zero. Action-change auxiliary supervision is an opt-in emotion training
  experiment, not part of the selected inference architecture.

Evidence: `docs/limu-full-imu.md`,
`artifacts/models/limu_full_imu/status.json`,
`artifacts/models/limu9_search/extension/final/sequence_diagnostic.json`,
`artifacts/models/sequence_order_20260831/comparison.json`,
`docs/regularization-pilot-2026-08-31.md`.
