# Compatible models for sequence and multi QA

Research date: 2026-08-31. Architecture was checked before searching, then
reconciled against current source and completed experiment artifacts. Liner
scholarly search was used for discovery; primary papers, author repositories
and model cards were used to check the recommendations. The broad Liner deep
research call returned HTTP 504; it was not treated as completed research.
A focused Liner search-agent comparison subsequently returned results. Its
generated synthesis was repetitive/truncated and imprecise about HAL, so the
HAL description below follows the actual paper and official implementation.
Liner's references also led to the additional VECTOR/MECoT and ActAlign checks.

**Recommendation:** retain the frozen-feature architecture initially. Diagnose
sequence learnability before replacing its alignment model; test a small CTC
temporal head and ATBA-style boundary learning. For multi, first test count/set
calibration, then explicit temporal action evidence and smaller shared encoders.
If the features are the limiting factor, evaluate local pretrained skeleton
features and a compact alternative video encoder. None of these recommendations
is a demonstrated CUHK-X accuracy improvement.

This is a broad, bounded compatibility inventory, not a claim to have enumerated
every model ever published. “Compatible” below means an identifiable integration
path with our inputs, labels, output constraints and resources. It does not mean
that foreign checkpoint weights can be loaded into our model unchanged.

## 1. Remember the actual architecture

See [the reconciled architecture snapshot](current-model-objective-2026-08-31.md).
There are two states that must not be conflated:

| Component | Selected checkpoint with measured scores | Newer implemented design / experiment |
|---|---|---|
| Video/text | Frozen InternVideo2 Stage 2 1B; four-frame windows; 64 windows per visual modality; 512-dimensional embeddings | No selected replacement |
| Visual inputs | Depth, Depth_Color, IR, Thermal; availability masks | No RGB or audio added |
| IMU | Frozen original LIMU-BERT UCI/base_v1 acceleration+gyro encoder, 72 features per wearable; magnetic residual; five-device query/quality fusion | Full-IMU path adds 17 auxiliary values plus 11 availability fields through zero-initialized Linear(28,72), then LayerNorm and 72→128→256 projection. Still the original six-channel pretrained encoder. Requires full cache preparation and downstream training |
| Skeleton | Handcrafted H36M-order 17-joint pose/motion/bone/confidence features | No pretrained skeleton encoder selected |
| Temporal representation | Three separate three-layer Transformers: one shared across visual streams, one IMU, one skeleton; width 256, four heads, FFN 1024 | Shared encoder architecture unchanged |
| Fusion/queries | Shared two-layer candidate self-attention and full-timeline cross-attention decoder; modality/time embeddings; missing-stream masking; quality-aware IMU weighting | No encoder-level cross-modal attention added |
| Multi | Four contextual candidate queries; scalar option logits; Deep Sets mean/max count head; exact-set NLL and MAP over 15 nonempty sets | R-Drop continuation tested without benefit; no selected count-model replacement |
| Sequence | Candidate-conditioned modality fusion produces a 64×4 score timeline; one-sided Drop-DTW scores all 24 orders; gold alignment + clustering, timeline reversal augmentation | Separate gold-cost + order-CE continuation completed; tied its matched control |

The full-IMU status records two real-recording probes, but no completed full
feature archives or downstream training. The scored checkpoint is format 26,
with SHA-256 fc272b06833479e73c1daa19b1a186aaf56fd819410af7a26c7cbea4990c4f41.
Do not attribute its accuracy to the newer auxiliary IMU branch.

Our output probability for a nonempty set S is:

    P(S | x) = P(K = |S| | x) × softmax over same-size sets [Σ option_logit_i]

Option representations already interact in self-attention. The limitation is
that the final within-count set energy is additive; it is not the absence of
all label interaction. There are no independent inclusion thresholds.

## 2. The measured problems differ

| Measurement | Train partition | Held-out subjects |
|---|---:|---:|
| Sequence, selected parent | 16/239 = 6.69% | 6/69 = 8.70% |
| Multi exact set, selected parent | 591/635 = 93.07% | 86/174 = 49.43% |
| Multi count-head accuracy | 93.70% | 56.90% |
| Multi: same ranking with gold count supplied | 98.11% | 140/174 = 80.46% |

The gold-count row is an oracle diagnostic, unavailable at inference. It
identifies opportunity in count selection but does not prove miscalibration is
the cause, or predict that a learned count head will reach 80.46%.

The sequence continuation changed only the sequence scoring modules. Its
order-CE treatment and gold-cost control both selected 7/69 = 10.14%, with
training accuracy 30/239 and 31/239 respectively. Consequently, another proposal
to “add CE over the 24 orders” must acknowledge that it has already been tried
in this restricted setting. Training the temporal representation with that
objective would be a different experiment, not a proven next improvement.

R-Drop alpha 1 also failed to beat its control or the parent in the completed
20-epoch continuation. Both selected outputs retained epoch zero. Do not present
either pilot as successful, or infer that all from-scratch regularization fails.

The parent head has approximately 10.22 million trainable parameters, versus
1,038 independent training recordings. About 9.22 million parameters are in
the temporal encoders and shared decoder; the count networks contain only
29,444. Capacity reduction should include the shared representation, not only
the count MLP. These counts are from the existing local diagnostic report.

**Priority by competition weight:** test metadata has 144 multi and 39 sequence
questions out of 682. Equal ten-percentage-point category gains would contribute
about 2.11 and 0.57 overall points respectively, assuming other categories do
not change. These are arithmetic sensitivities, not forecasts. Overall exact
match remains the selection metric.

Local evidence:

- [Sequence diagnostic](../artifacts/models/limu9_search/extension/final/sequence_diagnostic.json).
- [Sequence paired comparison](../artifacts/models/sequence_order_20260831/comparison.json).
- [Multi diagnostic](../artifacts/models/limu9_search/extension/final/multi_emotion_diagnostic_20260831.json).
- [Regularization pilot](regularization-pilot-2026-08-31.md).
- [Full-IMU status](../artifacts/models/limu_full_imu/status.json).
- Train/test feature archive category metadata was reread for this report; no test labels were used.

## 3. Sequence models and methods

The relevant supervision is an ordered action transcript without boundaries.
At test time we know the four candidate actions, but not their order. An
alignment benchmark that supplies the correct test transcript does not solve
our task. We must score all 24 orders or otherwise produce a valid permutation.

| Method and primary source | What it contributes | Compatibility and recommendation |
|---|---|---|
| [Drop-DTW, NeurIPS 2021](https://arxiv.org/abs/2108.11996) | Differentiable alignment that can skip outliers | **Already present.** Keep the one-sided constraint requiring all four actions. Audit match/drop scales and alignments before changing it. [Author code](https://github.com/SamsungLabs/Drop-DTW) is a reference, not a new pretrained QA backbone |
| [D3TW, CVPR 2019](https://arxiv.org/abs/1901.02598) | Discriminative learning from ordering supervision to avoid degenerate alignments | **High conceptual fit, cached features.** Our restricted 24-order CE pilot is related but is not a reproduction of D3TW. Next comparison must allow an appropriate temporal representation to learn and use the same trainable modules in the control |
| [CTC, ICML 2006](https://www.cs.toronto.edu/~graves/icml_2006.pdf) | Marginalizes unsegmented label alignments, with a blank symbol | **High-fit alternative decoder.** Produce four dynamic action scores plus blank per bin and evaluate CTC likelihood for all 24 valid permutations. Train from order labels. No pretrained CTC weights are required; avoid unconstrained greedy decoding that can omit/repeat actions |
| [CDFL, ICCV 2019](https://arxiv.org/abs/1909.13155) | Discriminates valid and invalid frame labelings with a constrained forward loss | **Medium priority.** Compatible weak supervision but a more involved HMM/GRU energy formulation. Our 24-order CE is not identical to its path-level objective. Prefer this after a simple CTC/order baseline |
| [MuCon, TPAMI 2021](https://arxiv.org/abs/1904.03116) | Consistency between framewise predictions and a transcript/duration representation | **Medium priority.** Adapt the two branches to candidate-conditioned classes and infer durations/order at test time. No test gold transcript. More moving parts than a four-action problem initially needs. [Official implementation](https://github.com/yassersouri/MuCon) uses an older environment |
| [ATBA, CVPR 2024](https://arxiv.org/abs/2403.19225) | Uses action transitions to obtain pseudo boundaries; trains first with video-level labels, then adds pseudo frame supervision | **Highest-priority named boundary method.** Adapt boundary evidence to our 64-bin candidate scores, then retain constrained permutation decoding. The paper's own inference does not require a gold transcript. Retrain the head; fixed dataset-class classifiers are not portable. [Official code](https://github.com/iSEE-Laboratory/CVPR24_ATBA) |
| [HAL, 2026](https://arxiv.org/abs/2602.24275) | Hierarchical latent action/visual variables, feature reconstruction and sparse/smooth action transitions | **Promising recent alternative, medium priority.** Cached-feature compatible in principle, but more complex and its slow-transition prior may blur short actions. Start with a small transition regularizer before the full latent architecture. [Official code](https://github.com/DMIRLAB-Group/HAL) exists; no ready CUHK-X checkpoint verified |
| [StepFormer, CVPR 2023](https://arxiv.org/abs/2304.13265) | Learns ordered step slots from video, using noisy narration for training | **Architecture adaptation, not a direct weight swap.** Our action-order labels could supervise four learned position slots and candidate assignment. Its original narration training and UniVL feature space differ. Inspect the released packed model and exact feature contract before reuse. [Repository](https://github.com/SamsungLabs/StepFormer) |
| [Pose-Aware Weakly-Supervised Action Segmentation, CVPRW 2025](https://arxiv.org/abs/2504.05700) | Pose-guided contrastive supervision improves action/boundary representations; pose can be omitted at inference | **Good sensor-specific auxiliary idea.** We already fuse pose; the new contribution would be supervision of temporal representation/boundaries. Validate pose identity, quality and alignment first. No official ready checkpoint verified in this search |
| [DuoCLR, ICCV 2025](https://arxiv.org/abs/2509.05543) | Skeleton representation pretraining with instance coherence and relative-order reasoning; Shuffle and Warp augmentation | **Useful pretraining idea, higher effort.** Original trimmed-to-untrimmed learning does not supply our missing action boundaries. Arbitrary QA-video cuts do not inherit action labels. No pretrained package verified here |
| [Set Interdependence Transformer, IJCAI 2022](https://www.ijcai.org/proceedings/2022/434) | Set-to-sequence permutation learning | **Secondary alternative.** Must be conditioned on video-derived evidence, not just action semantics. Four items permit exact 24-order scoring, so a generic autoregressive pointer decoder is not needed for computational efficiency |
| [POC: Set-Supervised Action Learning, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Lu_Set-Supervised_Action_Learning_in_Procedural_Task_Videos_via_Pairwise_Order_CVPR_2022_paper.html) | Pairwise ordering consistency across videos of the same procedural task; also supports transcript supervision | **Conditional fit across sequence/multi.** Its assumption that related task videos have similar order is unsafe for arbitrary action combinations. Prefer directly supervised within-video pairwise order from sequence labels; do not invent chronological labels for multi recordings |
| [ActAlign, 2025](https://arxiv.org/abs/2506.22967) | Generates a class's ordered sub-action description and aligns it to frames with DTW | **Candidate-description experiment, not an order solver by itself.** Could enrich ambiguous action candidates using cached additional text embeddings. Its generated sub-action script must never prescribe the chronological order of our four observed actions. Original [code](https://github.com/amir-aghdam/ActAlign) uses SigLIP features; adapting to InternVideo2 is untested |
| [MS-TCN](https://github.com/yabufarha/ms-tcn) / [ASFormer](https://github.com/ChinaYi/ASFormer) | Local temporal convolutions or hierarchical attention/refinement for action segmentation | **Architecture-only compatibility.** Their standard supervised segmentation training needs dense labels we lack. Borrow a small temporal stack and train with our order loss/CTC; do not claim their published recipe can run on order labels unchanged |

ATBA's original reported setup uses one GTX1080Ti; HAL reports an RTX3090 with
24 GB. Neither establishes that its unchanged recipe fits our 8 GB laptop.
Our short cached timelines make small adaptations plausible, but memory and
throughput must be measured locally. A successful paper comparison in frame
accuracy, segment F1 or IoU does not imply higher exact four-action order accuracy.

## 4. Multi-answer models and methods

We know the correct subset **among offered candidates**. We do not have an
exhaustive global action inventory for each recording. A correct negative option
is supervision for that candidate; it does not make all unasked actions negative.
The number of selected action types also differs from the number of temporal
occurrences: repeating one action must not inflate the answer count.

| Method and primary source | New contribution for us | Compatibility and recommendation |
|---|---|---|
| [Temperature calibration, ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) | Adjust relative confidence in count and within-count scores | **First low-cost experiment.** Fit separate positive temperatures before constructing P(S), using inner subject folds. One temperature applied to the final 15 scores cannot change argmax. This two-factor adaptation is our proposal, not a published guarantee of exact-set improvement |
| [ASM-Loc, CVPR 2022](https://arxiv.org/abs/2203.15187) | Explicit action-segment modeling, short-action sampling, pseudo instance refinement | **Best temporal-evidence model family for multi.** Start with candidate-specific multi-scale segment pooling, evidence extent and strongest supporting segments as count-head inputs. Keep exact-set NLL. Add pseudo boundaries only later. [Official code](https://github.com/boheumd/ASM-Loc) |
| [CoLA, CVPR 2021](https://arxiv.org/abs/2103.16392) | Contrastive learning using easy/hard snippets | **Second temporal stage.** Mine windows only after evidence becomes reliable; preserve candidate label masks. Pseudo-label errors can reinforce themselves. [Official MIT code and model links](https://github.com/zhang-can/CoLA); released I3D/action-class weights do not match our feature space |
| [DELU, ECCV 2022](https://github.com/MengyuanChen21/ECCV2022-DELU) | Video/snippet uncertainty for action-background ambiguity and progressive learning | **Later auxiliary candidate.** Needs an adapted evidence head; uncertainty is not automatically calibrated count probability. Released THUMOS model is not compatible with arbitrary four-option QA weights |
| [CO2-Net, ACM MM 2021](https://arxiv.org/abs/2107.12589) | Cross-modal consensus to suppress irrelevant features | **Optional fusion experiment.** Adapt its RGB/flow relationship to available sensors without assuming modality equality. Missing streams and asynchronous/low-quality IMU bins must remain masked. We already fuse modalities; consensus supervision is the incremental idea. [Code](https://github.com/harlanhong/MM2021-CO2-Net) |
| [Query2Label, 2021](https://arxiv.org/abs/2107.10834) | Label queries attend to local visual evidence | **Mostly already covered.** Our candidate queries already perform this role and interact. Fixed COCO label embeddings/classifiers cannot be assigned to A/B/C/D. Useful as a simpler head control, not a default upgrade. [MIT code](https://github.com/SlongLiu/query2labels) |
| [ML-Decoder, WACV 2023](https://arxiv.org/abs/2111.12933) | Efficient query decoding, group decoding, word-query variants | **Good simplification comparator.** Its scaling to thousands of labels is unnecessary for four options. Adapt dynamic text queries and retain the 15-set objective. Its word-query path is more relevant than fixed-class group outputs. [MIT code/model zoo](https://github.com/Alibaba-MIIL/ML_Decoder) |
| [Set Transformer, ICML 2019](https://proceedings.mlr.press/v97/lee19d.html) | Attention-based pooling of interacting set elements | **Conditional count-head alternative.** Substitute a tiny attention pool for mean/max only if diagnostics show lost count information. Existing query self-attention already models interaction; additional capacity may worsen generalization |
| [DeepSetNet, ICCV 2017](https://arxiv.org/abs/1611.08998) | Predicts set likelihood and cardinality | **Conceptual overlap with our baseline.** Do not propose “add a count head” as new. Study alternative factorization only as a matched small-head experiment |
| [Conditional Bernoulli Mixtures, ICML 2016](https://proceedings.mlr.press/v48/lij16.html) | Models dependent labels through a mixture of Bernoulli components | **Useful compact alternative set distribution.** A candidate-equivariant neural adaptation could model multiple plausible sets; exclude and renormalize the empty set, enumerate the remaining 15, and train exact-set NLL. Original implementation uses logistic/boosted predictors with EM; this neural version would be new adaptation |
| [Label Dependencies-aware Set Prediction Networks, ICASSP 2024](https://arxiv.org/abs/2304.07022) | Statistical label graphs plus set prediction | **Low priority.** Its fixed semantic-label correlation graph cannot become a graph of option letters. Semantic candidate-conditioned relationships are possible, but require different implementation and more evidence than our small dataset supplies |

Another small experimental alternative is a semantic pairwise set energy:

    E(S) = count_bias[|S|] + Σ unary_i + Σ pairwise_ij
    P(S) = softmax across all 15 nonempty sets [E(S)]

Pair scores must be symmetric functions of candidate/video evidence, with
option permutation respected. This would add explicit interactions in the
output energy; it would not be the first interaction anywhere in our model.
It is an engineering proposal, not an identified pretrained model. Prefer it
after count calibration and temporal evidence because the current count oracle
and overfitting gap already suggest simpler targets.

## 5. Pretrained models requiring new features or a separate QA branch

Do not directly dot-product unrelated model embeddings with InternVideo2 text
vectors. Either retain separate learned projections into our common head or
use a model's own matched text encoder. Cached dimension equality is insufficient.

| Model family | Useful role | Integration and release caveat |
|---|---|---|
| [MotionBERT / MotionBERT-Lite](https://github.com/Walter0807/MotionBERT) | Local skeleton motion features for both categories | High-priority sensor pilot following the existing [skeleton audit](skeleton-encoder-research-2026-08-30.md). H36M layout is relevant, but original 2D+confidence versus our exported 3D semantics still require adaptation. Use local windows or verified dense outputs; do not repeat a pooled whole-clip embedding 64 times |
| [ST-GCN++](https://github.com/kennymckormick/pyskl) | Compact alternative skeleton temporal representation | Official configs/model zoo exist. Choose topology and coordinate conventions explicitly; H36M17 is not NTU25. Compare a native-layout random-initialized control. PYSKL notes that the repository is no longer maintained |
| [InternVideo-Next Base/Large](https://github.com/OpenGVLab/InternVideo/blob/main/InternVideo-Next/README.md) | Alternative dense visual representation with detail-preserving self-supervision | Recent feature-encoder candidate, distinct from generative InternVideo2.5/3. [Author Base card](https://huggingface.co/revliter/internvideo_next_base_p14_res224_f16/blob/main/README.md) shows 16-frame input and 4096×768 token output. New extraction/projection/head training required; no assumption of direct alignment with our old text embeddings |
| [VideoPrism Base/Large and LvT variants](https://github.com/google-deepmind/videoprism) | Frozen local video tokens, or paired video-text embeddings | Official encoder sizes are 114M/354M, and LvT variants 248M/580M. Dense tokens and global LvT outputs serve different purposes. Code Apache-2.0, other materials CC-BY-4.0 per repository. Original runtime JAX/Flax; [Transformers integration](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/videoprism.md) now exists, so “JAX only” is outdated. Pin a tested revision |
| [V-JEPA 2 / 2.1](https://github.com/facebookresearch/vjepa2) | Motion-sensitive features; 2.1 explicitly targets temporally consistent dense representation | Author code/models exist. Use local windows and a learned text/fusion adapter. Not a direct text-similarity replacement. Exclude the robot-action-conditioned 2-AC planning branch from our QA design. Profile the selected encoder before committing 8 GB resources |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | Separate video QA comparator or locally run teacher | Apache-2.0 model card; supports video/time reasoning, but not our packed sensor tensors. Needs raw visual input and explicit constrained set/order output. 4B BF16 weights alone are roughly 8 GB in decimal units before overhead, so quantization/offload or another device would likely be necessary; no local fit measured |
| [MECoT / VECTOR, WACV 2026](https://arxiv.org/abs/2512.08979) | Event-by-event instruction tuning; targeted temporal-order diagnostics | Especially relevant task-wise: VECTOR includes four-event sequencing, but uses synthetic concatenated clips and a different candidate vocabulary. MECoT fine-tunes LLaVA-OneVision 7B on detailed descriptions; it is not a cached-head replacement. [Official code/checkpoint instructions](https://github.com/snumprlab/vector) exist. Borrow permutation/shuffle diagnostics first; reported full tuning used four 80 GB H100s |
| [InternVideo2.5 8B](https://github.com/OpenGVLab/InternVideo/blob/main/InternVideo2.5/README.md) / [InternVideo3 8B](https://github.com/OpenGVLab/InternVideo/blob/main/InternVideo3/README.md) | Larger separate QA/teacher experiment | Released generative video models, not upgrades to our 512-dimensional Stage 2 cache. InternVideo3 adds long-context/agent mechanisms; its published long-context performance is not a laptop resource guarantee. Lower initial priority; use permitted visual inputs only, no assumed audio or RGB |

The challenge explicitly excludes RGB and permits depth/IMU/radar/skeleton/
thermal/IR inputs. RGB-pretrained weights and RGB input data are different
questions: transferring a pretrained model to permitted non-RGB streams still
requires a validated preprocessing/domain-adaptation plan.
[Official challenge description](https://openaiotlab.github.io/CUHK-X-Challenge/).

No newly researched weights were downloaded, run, or license-cleared for final
redistribution in this task. Listed license notices are repository/model-card
observations, not legal conclusions. ATBA, HAL, ASM-Loc and StepFormer did not
show a root license in the inspected listings; establish reuse terms before
copying their code. Missing license verification does not imply a paper idea
cannot be studied or independently implemented.

## 6. Concrete experiment order

1. **Sequence sanity and learnability diagnostic.** Fit a tiny training-only
   subset (e.g. 16–32 recordings) without dropout/augmentation, compare a simple
   temporal head against the current one, inspect alignment matrices and check
   option permutation, time order and masks. Verify timestamp alignment across
   modalities and whether fixed 64 bins preserve short actions. Reversal of
   cached windows reverses window order, not the internal frames of each encoded
   window; distinguish this augmentation from re-encoding a physically reversed
   video. Poor training fit is evidence to investigate, not proof of a code bug.
   VECTOR/MECoT motivates testing semantic-order shortcuts, but constructing
   labeled event-swapped training videos requires known boundaries or reliably
   single-action training clips; arbitrary slicing does not provide those labels.

2. **Multi count/set calibration.** Fit two temperatures using out-of-fold
   training-subject predictions; compare the unchanged parent, calibrated joint
   MAP, and a diagnostic count-first/top-k rule. Count-first decoding is a
   different decision rule, not guaranteed optimal for exact-set accuracy.
   Do not calibrate on in-sample training logits or the final evaluation fold.

3. **Small temporal action-evidence branch.** Produce candidate-specific
   window scores, pool multiple segment lengths, and supply coverage/strongest
   evidence to the multi count head. Treat these as distinct action types, not
   event counts. Independent action activations can overlap. Keep the original
   exact-set likelihood and compare against an equal-capacity control.

4. **Sequence CTC comparison, then ATBA.** First change the alignment objective
   while holding input features and trainable capacity comparable. Score all
   24 orders at inference. If CTC cannot learn but the tiny-subset diagnostic
   passes, assess localization/feature quality before adding complex latent
   models. ATBA-style boundary pseudo-labels require a reliable warm start;
   begin with training labels, never supplied test order.

5. **Reduce shared capacity from fresh initialization.** Compare one versus
   three temporal layers, then independently test stronger dropout or weight
   decay. Do not treat a short continuation from an overfit representation as
   equivalent to training with regularization from the start. Assess all tasks.

6. **Upgrade evidence only if needed.** Compare current skeleton against a
   timestamp/identity-corrected control and local MotionBERT-Lite or ST-GCN++.
   Then compare one compact visual encoder (InternVideo-Next Base or VideoPrism
   Base) with the current encoder. The already implemented full-IMU branch is a
   separate feature experiment, not something this research needs to invent.

7. **Second-wave methods.** HAL, pose-guided boundary loss, CoLA, mixture/pairwise
   sets or a separate VLM should follow diagnosed residual errors. Avoid changing
   several simultaneously. Do not launch a large search just to choose another
   winner on the same four development subjects.

## 7. Evaluation and promotion requirements

Use subject-grouped outer folds, with every question for one recording confined
to one fold. Train adapters, pseudo labels, calibration and any fusion/ensemble
weights only within the corresponding training fold. The current validation
subjects have already selected many hyperparameters; they are development data,
not an untouched confirmation set.

Report overall exact accuracy, sequence exact order, multi exact set, decoded
count and count-head accuracy separately, plus false inclusions/missed options.
Pairwise temporal accuracy, calibration loss and localization quality are
diagnostics. One corrected sequence example changes this 69-example validation
score by 1.45 percentage points, so a one-example gain is weak evidence. Use
paired predictions, multiple seeds and subject-level uncertainty; do not count
repeated questions/windows as independent samples.

Maintain source/checkpoint/cache hashes, input layouts, masks, normalization,
sampling policy, runtime/memory and license provenance. Score all categories
at the same selected shared checkpoint, unless a separately validated routed
ensemble is explicitly being evaluated. Do not silently combine each category's
best epoch. Preserve the current submitted checkpoint until overall improvement
survives an appropriate evaluation.

This task changed research documentation only. It did not start training,
replace the selected checkpoint, upload private media/annotations, or submit
predictions. Search requests contained public method names and a technical
architecture description, not dataset files or question/answer rows.
