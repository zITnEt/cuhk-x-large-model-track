# Skeleton encoders for CUHK-X: evidence and experiment priorities

Research date: **30 August 2026**. This is a project-specific recommendation, not a measured improvement or an exhaustive leaderboard survey.

**Recommendation: run an adapted MotionBERT-Lite pilot and an ST-GCN++ 3D pilot first. Promote USDRL if dense temporal features improve action-order questions.** Universal-Skeleton is the most interesting language-aligned follow-up; SkateFormer is a compact supervised comparator with newly accessible author weights. Keep InternVideo2 and the existing QA decoders while testing the skeleton branch independently.

The important new evidence beyond the [earlier combined IMU/skeleton review](pretrained-imu-skeleton-models-2026-08-30.md) is a local training-data audit, direct CUHK-X evidence for MotionBERT, a verified SkateFormer Hugging Face release with conflicting license notices, and additional papers on temporal and multimodal representation learning.

## 1. What our skeleton data actually contains

The [CUHK-X paper, sections 5.2.1–5.3](https://arxiv.org/html/2512.07136v1#S5.SS2.SSS1) describes **17 3D joints from Human3.6M-compliant pose estimation** and an NTU-pretrained MotionBERT backbone for its skeleton HAR baseline. This supports our code's H36M layout assumption. Its reported **79.08% skeleton HAR accuracy** is under a different task/protocol, including an 80/20 random split for the main HAR experiment; it is **not** an expected competition QA score. The paper does not fully resolve how its 3D input was adapted to the original MotionBERT checkpoint.

I inventoried every unique training recording and read every skeleton frame in one median-sorted recording per source/subject: 36 recordings spanning all 18 training subjects. The [aggregate audit](skeleton-data-audit-2026-08-30.json) contains no raw joint arrays, answers, action-bearing paths, or subject identifiers. The [audit script](../scripts/audit_skeleton_research.py) is reproducible and reads training data only.

| Observed locally | Result | Modeling implication |
|---|---|---|
| Training questions versus distinct recordings | 4,087 questions; 1,333 recordings; 18 subjects | Repeated questions are not independent motion examples. Split and adapt by subject. |
| Recordings containing at least one skeleton JSON | HAU: 806/809; HARn: 476/524; total 1,282/1,333 | Preserve missing-modality handling. File presence is not proof of a usable pose throughout a clip. |
| Detailed sample | 4,398/4,398 first-person poses finite and shaped `[17,3]` | Shape compatibility is strong in this sample, but full-dataset pose validity was not audited. |
| Filename timestamps and frame indices | All inspected successive steps were 0.1 s and one frame | Native rate was 10 Hz in all 36 sampled recordings. Use actual timestamps, not retained-row indices. |
| Skeleton versus Depth frame count | Matched in all 36 sampled recordings | Supports common sampling intervals, but does not establish a zero synchronization offset. |
| Confidence | Every inspected first-person score was exactly 1 | These scores cannot rank pose quality in this sample. Do not build a confidence gate around them. |
| Coordinates | First-person pelvis x/y exactly zero; minimum joint z zero in every inspected frame | Consistent with centered/rebased exported poses, not global trajectories. Physical units and axis conventions still need explicit verification. |
| People per frame | 4,373 frames with one person; 25 with two | Selecting `payload[0]` can be unsafe; inspect continuity/identity and possible false detections. |
| Sampled sequence lengths | HARn: 6–75 frames, median 30; HAU: 32–623, median 168.5 | Fixed-duration windows need short-clip handling. Long HAU clips need local motion encoding before timeline reduction. |

These are sample findings except for the recording inventory. Constant confidence does not mean high-quality tracking. Large changes in apparent bone length also occur in the sample; the audit records variability but does not establish a calibrated quality threshold.

The current [extractor](../src/cuhkx/sensors.py) concatenates 51 centered coordinates, 51 frame differences, 48 bone coordinates and 17 scores: **167 populated values padded to 512**, then interpolates to 64 points. It skips invalid frames and discards filename timing. The [QA head](../src/cuhkx/stage2_head.py) has an independent skeleton projection and temporal Transformer, but those are trained from scratch. Its feature path applies L2 normalization followed by input LayerNorm.

## 2. Ranked pretrained encoder trials

Rank reflects suitability and implementation risk for this project, not an external benchmark ranking. “Author-linked” means a download is documented; “file listed” means the binary is visible in an author-associated repository. **No checkpoint was downloaded, loaded, or benchmarked in this research.**

| Priority | Paper / encoder | Why test it here | Release evidence | Main adaptation |
|---|---|---|---|---|
| **1** | **MotionBERT / MotionBERT-Lite**, ICCV 2023 — *A Unified Perspective on Learning Human Motion Representations* | Matching H36M-17 topology; direct precedent in the CUHK-X paper; time-preserving representations | [Paper](https://arxiv.org/abs/2210.06551); [author model zoo](https://github.com/Walter0807/MotionBERT): Lite 61 MB, full 162 MB, plus action-finetuned checkpoints, author-linked through OneDrive | Original input is 2D x/y plus confidence. Our xyz requires deliberate adaptation; matching three channels is insufficient. |
| **2** | **ST-GCN++**, ACM MM 2022 — *PYSKL: Towards Good Practices for Skeleton Action Recognition* | Established native-3D baseline with a straightforward feature backbone | [Paper](https://arxiv.org/abs/2205.09443); [model zoo](https://github.com/kennymckormick/pyskl/tree/main/configs/stgcn%2B%2B): direct OpenMMLab links for NTU60/120 joint, bone and motion models | H36M-17 to NTU-25 mapping, coordinate preprocessing and person-slot handling; PYSKL is unmaintained. |
| **3** | **USDRL / FoundSkelModel**, AAAI 2025 and TPAMI 2025 extension — *Foundation Model for Skeleton-Based Human Action Understanding* | Most directly relevant dense-representation candidate for sequence/order questions | [Paper](https://arxiv.org/abs/2508.12586); [author model zoo](https://github.com/wengwanjiang/FoundSkelModel): NTU3D/NTU2D/UAV/PKU-MMD pretraining and temporal-task weights, author-linked through OneDrive/Baidu | Verify the exact 3D checkpoint, matching backbone/config, topology and fixed sequence dimensions before integration. |
| **4** | **Universal-Skeleton**, 2026 preprint — *Toward Universal Skeleton-Based Action Recognition across Heterogeneous Skeletons and Open Vocabularies* | Heterogeneous input training and motion/text alignment suit candidate-answer scoring | [Paper](https://arxiv.org/abs/2604.17013); [author repository](https://github.com/jidongkuang/Universal-Skeleton); [epoch-360 checkpoint page](https://drive.google.com/file/d/17J3wiBKD0vpyJZSu7wlnIcn3u8cBouQh/view): 306,534,726 bytes with author SHA256 | Canonical 31-joint representation; H36M-17 is not a documented source mapping. Native text similarity must use its own text tower. |
| **5** | **SkateFormer**, ECCV 2024 — *Skeletal-Temporal Transformer for Human Action Recognition* | Compact supervised alternative after validating the NTU adapter | [Paper](https://arxiv.org/abs/2403.09508); [author hub](https://huggingface.co/JeonghyeokDo/SkateFormer); **file listed** in [`ntu120-xsub-joint`](https://huggingface.co/JeonghyeokDo/SkateFormer/tree/main/ntu120-xsub-joint): 14.6 MB `model.safetensors` | Raw NTU-25 must become its specific 24-joint partitioned input. Conflicting license notices need resolution before submission use. |
| **6 / reserve** | **MAMP**, ICCV 2023 — *Masked Motion Predictors are Strong 3D Action Representation Learners* | Motion-prediction pretraining is a good fit for limited labeled motion data | [Paper](https://arxiv.org/abs/2308.07092); [official code and author-linked weights](https://github.com/maoyunyao/MAMP) | NTU topology and temporal-position adaptation; storage accessibility and weight terms were not established. |

### MotionBERT: first test, with an explicit 3D contract

The [Lite configuration](https://github.com/Walter0807/MotionBERT/blob/main/configs/pretrain/MB_lite.yaml) specifies 17 joints, 243 maximum frames, hidden width 256 and representation width 512. [`get_representation`](https://github.com/Walter0807/MotionBERT/blob/main/lib/model/DSTformer.py) returns `[B,T,17,512]`; joint pooling can give temporal features directly compatible with the archive's 512-wide storage.

Use two clearly labeled options:

1. **Preferred adaptation trial:** retain H36M xyz, explicitly replace/adapt the input projection and fine-tune it plus the final backbone blocks using training subjects. Compare with the same architecture initialized randomly. If doing train-only self-supervised adaptation first, record its additional compute separately.
2. **Cheap frozen diagnostic:** convert the 3D pose to virtual-camera 2D projections, append a constant confidence channel, and apply the documented 2D normalization. This is synthetic projection transfer, not recovered original image coordinates. Compare more than one view and retain the existing 3D descriptors.

Do not feed z as confidence, and do not judge a frozen, randomly replaced input layer as a fair pretrained baseline. The original [action loader](https://github.com/Walter0807/MotionBERT/blob/main/lib/data/dataset_action.py) also uses 2D keypoints with scores; choosing an NTU action checkpoint does not itself remove this mismatch. Lite pretraining and the full action-finetuned model are distinct experiments.

### ST-GCN++: establish a trustworthy 3D comparator

Start with the NTU120 XSub **joint-only** checkpoint: [`j.pth`, author-linked](http://download.openmmlab.com/mmaction/pyskl/ckpt/stgcnpp/stgcnpp_ntu120_xsub_3dkp/j.pth). The [matching config](https://github.com/kennymckormick/pyskl/blob/main/configs/stgcn%2B%2B/stgcn%2B%2B_ntu120_xsub_3dkp/j.py) uses `PreNormalize3D`, 100 sampled frames, two person slots and 256 backbone channels. These are checkpoint preprocessing choices, not an assertion that our recordings last 100 frames.

Two adaptation routes are worth comparing: explicit H36M-to-NTU anatomical imputation while preserving the original graph; or a native 17-node graph with partial transfer of compatible channel/temporal weights. The latter must also adapt graph parameters and joint-dependent batch normalization. Do not silently discard mismatched parameters with `strict=False`.

The [PYSKL backbone](https://github.com/kennymckormick/pyskl/blob/main/pyskl/models/gcns/stgcn.py) accepts `[B,M,T,V,C]` and returns person/channel/time/joint features. Preserve time before its classification head pools it. Map shoulders, limbs and trunk by meaning; missing fingertips/thumbs/toes are imputed estimates, not observed evidence. Start with one stream, then add the matching bone stream only if it improves held-out QA.

### USDRL: strongest temporal research lead, but inspect release details

USDRL learns spatial, temporal and instance representations, and evaluates detection/segmentation as well as recognition. The paper's NTU setup uses 1024-wide stream representations, so a 512-wide cache cannot necessarily store the desired dense output unchanged. [Paper implementation details](https://arxiv.org/html/2508.12586v1#S4.SS2).

There is a useful code-level warning: the inspected [`model/DSTE.py`](https://github.com/wengwanjiang/FoundSkelModel/blob/main/model/DSTE.py) hardcodes temporal length 64 and spatial length 34 in several layers. Its downstream `detect=True` branch returns dense features, whereas recognition pools them. This file alone does not prove compatibility with the advertised NTU3D checkpoint: **match the archived model to its exact config**. Use the learned temporal stream or verified dense-task output; do not interpolate spatial joint tokens and assume they are chronological evidence without checking the implementation.

### Universal-Skeleton and SkateFormer: useful second-wave trials

Universal-Skeleton documents Kinect20/25, COCO17 and SMPL22 mappings; COCO17 is not H36M17. Its validity masks guard canonicalization, but are not passed to the encoder as attention masks; one observed person is replicated into the second slot. A custom H36M mapping therefore still needs a missing-joint strategy and explicit QA-side validity handling. Its own motion/text similarity could supply calibrated option scores or training supervision, but cannot be directly dot-producted with InternVideo2 text embeddings. [Canonicalization contract](https://github.com/jidongkuang/Universal-Skeleton#-unified-skeleton-representation).

SkateFormer added author-hosted Hugging Face weights on **3 August 2026**. Its documented input is `[B,3,64,24,2]` after NTU joint partitioning, and `index_t` carries normalized sample times. This improves release usability but does not solve our topology mismatch. Use local-window embeddings or features before global pooling, rather than original NTU logits as QA answers. [Release and packaging](https://github.com/KAIST-VICLab/SkateFormer#-hugging-face), [input contract](https://huggingface.co/JeonghyeokDo/SkateFormer#preprocessing).

## 3. Additional papers worth reading

These are method leads rather than verified ready-to-load choices for our pipeline.

| Paper | Useful idea for this project | Why not the first checkpoint trial |
|---|---|---|
| **OSKAR**, NeurIPS 2025 — *Omnimodal Self-supervised Knowledge Abstraction and Representation* | Predict masked modality features using modality-specific momentum targets; studies transfer to QA as well as recognition. [Project](https://multimodal-oskar.github.io/) | The [official code](https://github.com/Moo-osama/oskar) documents MotionBERT skeleton tokens, V-JEPA video tokens and multimodal pretraining. I did not establish a downloadable trained OSKAR fusion checkpoint. This is not a new drop-in raw-xyz encoder. |
| **DuoCLR**, ICCV 2025 — *Dual-Surrogate Contrastive Learning for Skeleton-based Human Action Segmentation* | Relative-order reasoning and synthetic action permutations target the gap between trimmed recognition and continuous sequences. [Paper](https://openaccess.thecvf.com/content/ICCV2025/html/Tian_DuoCLR_Dual-Surrogate_Contrastive_Learning_for_Skeleton-based_Human_Action_Segmentation_ICCV_2025_paper.html) | No official downloadable checkpoint verified here. Apply order objectives only where training labels support the transformation. |
| **Heterogeneous Skeleton-Based Action Representation Learning**, CVPR 2025 | Explicitly addresses topology and 2D/3D heterogeneity rather than treating joint count as sufficient. [Paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_Heterogeneous_Skeleton-Based_Action_Representation_Learning_CVPR_2025_paper.pdf) | Useful adapter research; a ready-to-use author checkpoint was not established in this review. |
| **Skeleton-to-Image Encoding (S2I)**, March 2026 preprint | Arranges body-part joint coordinates into images and adapts MAE/DiffMAE; potentially avoids a fixed graph topology. [Paper](https://arxiv.org/abs/2603.05963) | The method includes skeleton-domain pretraining. Feeding a rendered skeleton or coordinate image into frozen InternVideo2 is not a reproduction. No task-ready author checkpoint verified here. |

## 4. Data and integration changes most likely to matter

The following are proposed experiments, not established improvements.

1. **Keep native time until after motion encoding.** Parse filename timestamps and frame indices. Encode overlapping physical-duration windows, then sample/pool embeddings onto the same centers as the visual timeline. Try 2- and 4-second local contexts initially; treat these as hypotheses. Retain duration and actual elapsed time for speed-sensitive questions. Interpolating 10 Hz to a larger frame count creates no new motion evidence.
2. **Handle short clips and gaps explicitly.** Use checkpoint-compatible padding/resampling while retaining valid duration outside the pretrained encoder. Do not stretch every subsecond clip into a fictitious long action. Keep missing-frame masks and gap durations; the current whole-modality mask cannot express bad intervals.
3. **Audit identity and pose quality.** Compare first-person selection with continuity-based selection on training clips, using bone consistency and pose changes as diagnostics. Scores equal to one cannot select the correct person. Do not interpret normalized first-person coordinates as global positions or infer inter-person distance from them.
4. **Preserve useful scalar motion cues separately.** Test pelvis height relative to the exported frame minimum, joint angles, true-time speed summaries and clip duration alongside learned embeddings. They may help motion-style questions. Per-frame recentering and feature L2 normalization can remove useful magnitude information. Treat height as a relative pose cue, not calibrated room height.
5. **Keep QA fusion intact for the first comparison.** Replace only the skeleton features; leave IMU, visual features, shared query decoder, answer-set likelihood and Drop-DTW decoding fixed in design. Retrain the QA head for every feature change. Do not repeat a globally pooled clip embedding 64 times and claim to preserve action order.
6. **Version feature semantics and dimensions.** MotionBERT's pooled 512-dimensional features fit existing storage. Zero-padding ST-GCN++'s 256-dimensional features is a small integration baseline, but recheck L2/LayerNorm behavior. For wider encoders, store native features separately and learn `D_skeleton -> 256` inside the head, or explicitly train a projection. Do not truncate dimensions or reuse an old cache solely because its array shape matches.
7. **Cache only after adaptation is fixed.** Frozen local features can be cached once per recording and reused across its questions. Fine-tuning the backbone or its input adapter invalidates that cache. On the documented 8 GB GPU, extract one encoder at a time; memory fit and throughput remain unmeasured.

The intended flow is: **timestamped H36M poses → quality/layout adapter → local pretrained motion encoder → time-aligned features → existing skeleton temporal encoder → existing shared QA decoder**. A later ablation can remove the extra skeleton temporal Transformer if it proves redundant.

## 5. A controlled experiment sequence

| Stage | Comparisons | Purpose |
|---|---|---|
| **A: controls** | Video+IMU without skeleton; current skeleton; improved time/quality handling with existing descriptors; a small native H36M encoder trained from scratch | Separate preprocessing gains, modality contribution and pretraining gains. Retrain each head; inference-only masking is not a fair ablation. |
| **B: first encoders** | Adapted MotionBERT-Lite; ST-GCN++ joint; corresponding random-initialized architectures. Hold IMU fixed. | Select by overall exact-match QA, with per-category reporting. Include a frozen diagnostic only where its input contract is valid. |
| **C: temporal upgrade** | Best B model versus USDRL temporal features, using the same local-window budget | Establish whether sequence gains survive the adapter and cache changes. |
| **D: complementary evidence** | Replacement versus learned features plus existing descriptors; optionally Universal-Skeleton option-score fusion or SkateFormer | Test actual complementarity rather than assuming more streams help. |
| **E: final confirmation** | Best small set across another subject split and at least three seeds | Guard against selecting a model from a favorable split or seed. |

Use the current subject-disjoint validation mechanism, identical question/recording partitions and comparable tuning budgets. Exclude validation/test subjects from normalization fitting, self-supervised adaptation, contrastive queues, synthetic sequence assembly and teacher-target fitting. Never use action names embedded in training paths as input features; test paths are anonymized. Avoid external CUHK-X-derived checkpoints unless their training subjects and provenance exclude leakage into the evaluation fold.

Record overall exact match, category/source/subject results, predictions with and without skeleton evidence, missing-modality results, extraction time, peak VRAM and checkpoint provenance. For uncertainty, bootstrap paired accuracy differences by subject, not individual question rows. The 809 emotion questions make speed/style preservation relevant, but pose-only models cannot be assumed to resolve object identity or intent. Sequence has 308 questions: even a 10 percentage-point sequence gain alone contributes only about **0.75 points overall** on the training question mix.

Use a small pilot with a consistent budget to reject broken adapters, then keep the existing final head-training budget for serious comparisons. Do not launch the full hyperparameter search for every published architecture before confirming its feature quality.

## 6. Release and license checks

These are source observations, not a legal eligibility determination. Preserve the exact code revision, model revision, checksum, preprocessing config and separate weight/data terms.

- **MotionBERT and PYSKL:** repositories label the code Apache-2.0. Inspect downloaded weight notices separately. [MotionBERT](https://github.com/Walter0807/MotionBERT), [PYSKL](https://github.com/kennymckormick/pyskl).
- **USDRL:** the README says MIT, while GitHub identifies the linked license as Apache-2.0. Record the discrepancy and inspect the exact release's license and weight notices. [Repository](https://github.com/wengwanjiang/FoundSkelModel#license).
- **Universal-Skeleton:** repository labels MIT and provides the epoch-360 file checksum. Its dataset/dependency terms still matter. [Release](https://github.com/jidongkuang/Universal-Skeleton).
- **SkateFormer:** the current hub card says MIT, but the author README still restricts code and checkpoints to research/education without further permission. Do not silently treat the new hub label as resolving this conflict. [Model card](https://huggingface.co/JeonghyeokDo/SkateFormer#license), [author restriction](https://github.com/KAIST-VICLab/SkateFormer#license).
- **MAMP:** this review did not establish the applicable weight license; verify before adoption. [Repository](https://github.com/maoyunyao/MAMP).

## 7. Verification limits

Primary papers, author repositories, code/configuration files and author-linked model pages were checked. Some OneDrive/raw-file requests failed; those models are explicitly marked author-linked rather than successfully downloaded. SkateFormer's selected safetensors file was listed; Universal-Skeleton's checkpoint landing page was accessible. Neither binary was executed.

The training-data audit ran successfully and its script passes Ruff. No production model code, existing training settings or earlier research files were changed. No model training, accuracy benchmark, competition submission or dataset upload was performed. The next concrete work is the timestamp/layout adapter and the paired MotionBERT-Lite versus ST-GCN++ experiment—not an unqualified claim that any published score will transfer to CUHK-X QA.
