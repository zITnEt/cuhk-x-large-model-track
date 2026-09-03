# Pretrained IMU and skeleton encoders for CUHK-X

Research date: 30 August 2026. Research used the requested Agentic Search by Liner, followed by checks of primary papers, author repositories, configurations, and model cards. This is a targeted checkpoint review, not an exhaustive survey or a measured accuracy result.

**Recommendation:** first test **LIMU-BERT-X** for IMU, then **UniMTS** and **PRIMUS**. For skeletons, compare **MotionBERT-Lite with an explicit input adapter** against **ST-GCN++ with an explicit joint-layout adapter**. **USDRL/FoundSkelModel** is particularly relevant to temporal questions; **Universal-Skeleton** is a promising newer motion-language alternative. None is a verified drop-in replacement for the current inputs.

Keep InternVideo2 frozen and retain the existing QA decoder, answer-set prediction, and Drop-DTW order decoding. Replace or augment the handcrafted sensor descriptors with learned local-window features. Rankings below reflect integration cost and input compatibility, not a claim that one model has the highest CUHK-X accuracy.

## What our code actually needs

The inspected [sensor extractor](../src/cuhkx/sensors.py) and [shared QA head](../src/cuhkx/stage2_head.py) establish:

| Current implementation | Consequence for transfer learning |
|---|---|
| IMU uses five devices: WTC, WTLA, WTRA, WTLL, WTRL. Each contributes acceleration, angular velocity, quaternion and two magnitudes. | Most pretrained IMU encoders accept only acceleration and/or gyro. Preserve quaternions in a separate auxiliary path; do not put them into unrelated pretrained channels. |
| IMU has 65 populated features, padded to 512. Skeleton has 167 populated features, padded to 512. | These are not pretrained embeddings. Matching the video's dimension does not align their semantics. |
| Skeleton input is a 17-by-3 keypoint array treated as Human3.6M-order 3D pose, plus confidence. | H36M-17, COCO-17, NTU-25 and SMPL-22 have different joint meanings, not merely different array lengths. Coordinate conventions still need a data-level check before transfer. |
| Both streams become 64 clip-wide interpolated points. | Encode local motion before reducing the timeline. A pretrained encoder cannot recover movement already discarded by sampling. |
| Skeleton extraction takes the first person in each valid frame, subtracts the pelvis, and calculates velocity by frame differences. Invalid frames are skipped. | Check person consistency, real timestamps, missing-frame gaps and whether useful root motion is lost. Current velocity is displacement per retained frame, not velocity per second. |
| Sensors already have independent projections and independent three-layer temporal Transformers. | Adding another randomly initialized Transformer alone does not constitute pretraining. The shared QA head must be retrained for changed feature semantics. |

The existing [six-recording audit](imu-data-spot-check-2026-08-30.json) found approximately 10 readings/s, acceleration in g and angular velocity in degrees/s. That rate is a spot-check result, not a dataset-wide guarantee. The previous review reports 4,087 training questions but only 1,333 distinct recording paths across 18 subjects. Repeated questions do not provide independent motion recordings. See the [earlier IMU review](imu-research-review-2026-08-30.md) for broader learning-method research.

## IMU checkpoint shortlist

“File listed” means a weight artifact is visible in an author-associated repository or hub. “Author-linked” means the authors provide a download destination. Neither means that we downloaded, loaded, or benchmarked the binary.

| Priority | Model and learning approach | Checkpoint evidence and expected input | Fit for this project |
|---|---|---|---|
| **1: cheapest first trial** | **LIMU-BERT-X**, MobiCom 2025 experience work; lightweight sensor representation pretraining. Authors report 1.43 million hours from 60K couriers and 1.1K phone models. | **File listed:** [weights/limu_bert_x.pt](https://github.com/WANDS-HKUST/LIMU-BERT_Experience/blob/main/weights/limu_bert_x.pt), shown as 221 KB. The documented `base_v4` configuration uses 6 features, 20 samples and hidden width 72. [Repository](https://github.com/WANDS-HKUST/LIMU-BERT_Experience), [configuration](https://github.com/WANDS-HKUST/LIMU-BERT_Experience/blob/main/config/limu_bert.json). | Share the encoder across five devices, retain device identity, and learn fusion. Small enough to make adaptation inexpensive in principle. Phone/courier motion differs from limb-mounted sensors. **20 samples is not a sampling rate:** verify checkpoint normalization and physical window duration rather than assuming compatibility with 10 Hz. |
| **2: best explicit multi-location support** | **UniMTS**, NeurIPS 2024; text-aligned graph encoder pretrained on synthetic IMU signals derived from HumanML3D motion. | **Released on author hub:** [xiyuanz/UniMTS](https://huggingface.co/xiyuanz/UniMTS), `checkpoint/UniMTS.pth`. Custom input groups acceleration/gyro by device and maps locations into 22 body nodes. Loader resamples to **20 Hz** and defaults to 200 samples. [Code](https://github.com/xiyuanzh/UniMTS), [loader](https://github.com/xiyuanzh/UniMTS/blob/main/data.py). | Particularly relevant to five body locations. Map devices anatomically; do not copy another dataset's joint indices. Synthetic-to-real and mounting differences remain. Use sliding windows across the full clip rather than the example's first-ten-seconds truncation. |
| **3: multimodal transfer trial** | **PRIMUS**, ICASSP 2025; approximately 1.4M-parameter CNN/GRU combining IMU self-supervision, video/text alignment and neighbor supervision. | **Author-linked:** [Zenodo record](https://zenodo.org/records/15147513) explicitly linked from the [official repository](https://github.com/Nokia-Bell-Labs/pretrained-imu-encoders). The paper uses six-axis, head-mounted EgoExo4D IMUs in five-second segments. The repository example selects a 50 Hz configuration; verify the downloaded checkpoint's matching configuration. [Paper](https://arxiv.org/html/2411.15127v3). | Useful semantic initialization, but head motion and our limb/body motion differ. Encode devices separately with shared weights before fusion. Keep its multimodal representation head initially. Its CLIP4Clip space is not InternVideo2's space. Direct Zenodo retrieval failed in this review; release evidence comes from the authors' repository. |
| **4: conservative older baseline** | **LIMU-BERT**, SenSys 2021; masked IMU representation learning on public mobile-sensing datasets. | **Repository documents included weights** under `saved/`, with `embedding.py` for feature extraction. Example preprocessing uses 20 Hz and 120 samples, or six seconds. Six- and nine-feature variants exist; select the matching one. [Official repository](https://github.com/dapowan/LIMU-BERT-Public). | Useful comparator to X and to a small encoder trained from scratch. Do not concatenate all five devices into a pretrained six-channel input. Low-rate training is relatively relevant, although transfer to body-worn placements is unproven. |
| **5: acceleration-only comparator** | **OxWearables HARNet**, self-supervised wearable ResNet pretrained using UK Biobank data. | **Author-linked weights and Torch Hub loaders:** `harnet5`, `harnet10`, `harnet30`. Inputs are three-axis acceleration at 30 Hz: 150, 300 or 900 samples respectively. Its feature extractor is pretrained; the newly requested classifier is not. [Official repository](https://github.com/OxWearables/ssl-wearables). | Strong practical alternative for an acceleration-only ablation, initially using the shortest window. Gyro/quaternion require separate features. Wrist activity and 30 Hz sampling still differ from this project. |
| **6: lower-priority comparison** | **ImageBind IMU tower**, CVPR 2023; image-anchored multimodal alignment. | **Author-linked full checkpoint:** `imagebind_huge.pth` in the [official model release](https://github.com/facebookresearch/ImageBind). The [implementation](https://github.com/facebookresearch/ImageBind/blob/main/imagebind/models/imagebind_model.py) specifies `[6, 2000]` IMU input and 1024-dimensional final embeddings for the released Huge model. | Substantial temporal mismatch and more extraction work. Upsampling low-rate observations to 2,000 points adds no information. Extract only the needed tower if tested; avoid retaining the full multimodal model on the 8 GB GPU. |

**UniMTS detail that changes implementation:** the custom script defaults to `gyro=0` and `stft=0`; it reads six-channel groups but removes gyro channels by default. Its graph encoder can be configured differently, but a command-line switch does not make a three-channel checkpoint compatible with six channels. Inspect the saved first-layer shape before choosing flags. The default graph encoder pools to 512 dimensions; use successive windows or expose features before temporal pooling. Also, the custom loader creates masks, but the shown evaluation loop does not pass them to the model. Implement and verify validity handling explicitly. [Evaluation code](https://github.com/xiyuanzh/UniMTS/blob/main/evaluate_custom.py), [model wrapper](https://github.com/xiyuanzh/UniMTS/blob/main/contrastive.py), [graph encoder](https://github.com/xiyuanzh/UniMTS/blob/main/model.py).

**IMU2CLIP is a research lead, not a first implementation dependency.** Its [official repository](https://github.com/facebookresearch/imu2clip) is archived and documents training/downstream use, but this review did not establish a clearly downloadable official pretrained checkpoint. Third-party mirrors are not equivalent to verified author releases. PRIMUS offers a clearer released-checkpoint route from this family.

## Skeleton checkpoint shortlist

| Priority/use | Model | Checkpoint and native representation | Adaptation and temporal QA suitability |
|---|---|---|---|
| **First pilot: matching joint layout** | **MotionBERT / MotionBERT-Lite**, ICCV 2023; motion representation learning through 3D recovery. | **Author-linked:** pretrained full and Lite models, listed as 162 MB and 61 MB. H36M-17; standard input is **2D x/y plus confidence**, not 3D xyz. `get_representation` returns per-frame/per-joint features; documented maximum is 243 frames. [Official model zoo](https://github.com/Walter0807/MotionBERT). | Closest joint topology. Use a deliberate 3D input-projection adaptation with fine-tuning, or a separately validated virtual-projection experiment. Never silently interpret z as confidence. Pool joints while retaining time; do not use the pose-regression output as the learned embedding. |
| **First pilot: established 3D action baseline** | **ST-GCN++**, PYSKL/ACM MM 2022; supervised graph/temporal action encoder. | **Author-linked direct weights:** NTU60/120, 3D joints/bones/motion and separate 2D models. [Model zoo](https://github.com/kennymckormick/pyskl/tree/main/configs/stgcn%2B%2B). Example NTU120 3D configuration samples 100 frames, uses NTU topology and two person slots, and a 256-channel classifier input. [Configuration](https://github.com/kennymckormick/pyskl/blob/main/configs/stgcn%2B%2B/stgcn%2B%2B_ntu120_xsub_3dkp/j.py). | Native 3D, but NTU-25 is not H36M-17. Compare explicit imputation to NTU topology with partial weight transfer to a 17-node graph. Remove classification/global-time pooling for temporal features. PYSKL is marked unmaintained; isolate dependencies. |
| **High relevance to action order** | **USDRL / FoundSkelModel**, AAAI 2025 work and TPAMI extension; self-supervised dense skeleton representations. | **Author-linked model zoo:** pretrained NTU3D, NTU2D, UAV and PKU-MMD models, plus detection/segmentation weights via OneDrive/Baidu. [Repository](https://github.com/wengwanjiang/FoundSkelModel), [paper](https://arxiv.org/html/2508.12586v1). | Dense temporal features and temporal-task evaluation make it attractive for our sequence branch. Choose a 3D checkpoint deliberately; the available 17-joint 2D variants do not solve our 3D mismatch. Joint mapping, exact archive contents and encoder output extraction still need verification. |
| **Newer motion-language trial** | **Universal-Skeleton**, 2026 preprint/release; heterogeneous skeleton and text alignment. | **Author-linked:** `universal_skeleton_ntu60_humanml3d_epoch360.pth`, 306,534,726 bytes, with SHA256 in the [repository](https://github.com/jidongkuang/Universal-Skeleton). Supports Kinect20/25, COCO17 and SMPL22 through a canonical 31-joint representation. | Strong conceptual match for candidate-answer scoring. **H36M17 is not among the documented mappings**; add a semantic mapping and handle imputed joints. Use its own text encoder for native similarity, or train an adapter into our QA system. More promising than treating an NTU class label as a QA answer. |
| **Self-supervised 3D alternative** | **MAMP**, ICCV 2023; masked motion prediction. | **Author-linked** pretrained models via USTC storage in the [official repository](https://github.com/maoyunyao/MAMP). Studies NTU60, NTU120 and PKU-MMD. [Paper](https://arxiv.org/abs/2308.07092). | Suitable motion-sensitive objective for limited labeled data. NTU-based checkpoints need 25-to-17 topology adaptation. Use the encoder, not the reconstruction decoder. Validate time/position embedding changes; download-host accessibility and license remain to be checked. |
| **Supervised Transformer alternative** | **SkateFormer**, ECCV 2024; skeletal-temporal attention. | **Author-linked** `pretrained.zip` containing NTU60/120, interaction and NW-UCLA models. [Repository](https://github.com/KAIST-VICLab/SkateFormer). | Useful later comparator, especially for interaction recognition. Topology-specific partitions make H36M adaptation more involved. Begin with one joint stream rather than the complete ensemble. Code and checkpoints are restricted to research/education without further permission. |
| **Alternative graph baseline** | **CTR-GCN**, ICCV 2021. | **Author-linked** NTU60/120 joint, bone and motion checkpoints in the [PYSKL model zoo](https://github.com/kennymckormick/pyskl/tree/main/configs/ctrgcn). | Test instead of ST-GCN++ if desired, not as another mandatory experiment. It has the same core topology/coordinate compatibility issues. Extract backbone features rather than original dataset logits. |
| **Later text-motion retrieval route** | **TMR**, ICCV 2023. | **Download script and separated motion/text encoder weights** in the [official repository](https://github.com/Mathux/TMR). Released models expect HumanML3D Guo motion features, including KIT motions converted into that representation. | Relevant to language-based reranking, but H36M xyz cannot directly replace the expected motion feature vector. Skeleton retargeting, root motion, rotations and normalization make it a higher-effort experiment. Start with a native action encoder first. |

MotionBERT's action fine-tuning pipeline also uses 2D pose detections with confidence; selecting its NTU action checkpoint does **not** remove the 2D-versus-3D issue. [Action documentation](https://github.com/Walter0807/MotionBERT/blob/main/docs/action.md), [data loader](https://github.com/Walter0807/MotionBERT/blob/main/lib/data/dataset_action.py).

SkeletonMAE-style methods are relevant learning approaches, but this review does not promote an ambiguously identified SkeletonMAE release over MAMP's explicit author checkpoint link. Pose-lifting and motion-generation models should not be assumed to be pretrained action encoders merely because they process skeletons.

## How to integrate the selected encoders

The following is a proposed design, not a reproduction claim:

```mermaid
flowchart LR
  I[Raw timestamped IMU readings] --> IW[Physical-duration windows and validity]
  IW --> IE[Pretrained IMU encoder]
  IE --> IP[Device-aware pooling and learned projection]
  S[Original skeleton sequence and confidence] --> SA[Joint and coordinate adapter]
  SA --> SE[Pretrained skeleton encoder]
  SE --> SP[Joint pooling while retaining time]
  IP --> IT[Existing IMU temporal encoder]
  SP --> ST[Existing skeleton temporal encoder]
  V[Frozen InternVideo2 features] --> Q[Existing shared QA decoder]
  T[Question and candidate embeddings] --> Q
  IT --> Q
  ST --> Q
  Q --> O[Existing single, set and order decoders]
```

1. **Use the raw readings, not the padded descriptor cache, as pretrained-encoder input.** Current tanh scaling is part of the handcrafted baseline, not necessarily a checkpoint's normalization. Preserve the old cache as a comparison.
2. **Retain physical time.** Start with each checkpoint's supported window duration, then evaluate shorter local windows when justified. Sample local embeddings around visual-window centers; check clock alignment instead of assuming equal normalized indices are synchronized. Do not stretch every complete recording into a single fixed-duration action clip.
3. **For single-device IMU models, share weights across devices.** Keep device identity and per-window validity before pooling. Encode the existing acceleration and gyro measurements; do not try to reconstruct acceleration from quaternions. Retain orientation and posture features through a small side branch if useful.
4. **Adapt skeleton semantics explicitly.** Named joints, coordinate axes, root conventions and units must agree. Some NTU hand/foot landmarks are absent from H36M; duplicating joints does not recover them. Compare declared imputation with a topology-adapted model, recording which weights are reinitialized. Supply confidence through a side path or deliberately modified input layer, not an unexplained extra checkpoint channel.
5. **Start with frozen feature extraction where inputs are compatible.** Cache per recording/window once. Train projections and the existing QA head; then test small-scale encoder fine-tuning. When the input layer or graph has changed, a frozen zero-adaptation trial is not a fair assessment of the original checkpoint.
6. **Make feature dimensions explicit.** The current archive requires 512 coordinates for every stream. For a 72- or 256-dimensional frozen embedding, padding plus the existing learned sensor projection is a minimal baseline, although normalization must be checked. A cleaner feature-cache revision stores native dimensions and learns `d_sensor -> 256`. Larger embeddings need an explicit projection or schema change. Version the extractor and retrain heads even if the final arrays keep the same shape.
7. **Do not directly dot-product unrelated embedding spaces.** UniMTS/PRIMUS/ImageBind/TMR language alignment does not automatically align them with InternVideo2. Learn fusion using training questions, or score options with a model's matching text tower and calibrate scores on validation.
8. **Preserve temporal evidence.** Use per-time backbone features or multiple local-window embeddings. One clip embedding repeated 64 times cannot supply action order. Keep the existing full-timeline decoder and Drop-DTW implementation.

## Small experiment plan

All experiments use the same subject-disjoint split, seeds, window budget and QA-head training budget. “Existing sensors” means the current handcrafted features.

| Stage | Comparisons | Decision |
|---|---|---|
| **A: controls** | Video only; video + existing IMU; video + existing skeleton; video + both. Add a native-rate small sensor encoder or local-window-statistics baseline. | Establish actual modality contribution and separate better sampling from pretraining. |
| **B: IMU** | Replace only IMU with LIMU-BERT-X, UniMTS or PRIMUS; retain the same skeleton branch. Include the selected architecture with random initialization. | Select by held-out overall exact-match QA accuracy, not an external HAR score. |
| **C: skeleton** | Compare adapted MotionBERT-Lite and ST-GCN++; promote USDRL or Universal-Skeleton if adapter checks succeed. Keep IMU fixed. | Separate input-adapter failures from representation quality. Avoid launching all candidates at once. |
| **D: combine** | Best IMU alone, best skeleton alone and both; compare replacement versus adding pretrained features alongside existing descriptors. | Measure complementary gains and whether sensors harm already-correct video predictions. |
| **E: adapt** | Frozen encoder versus partial fine-tuning; optionally train-only self-supervised adaptation or distillation from cached permitted video streams. | Keep extra complexity only if gains survive another subject split and multiple seeds. |

Exclude validation/test subjects from normalization fitting, self-supervised adaptation, contrastive queues and model selection. Keep every question and overlapping window from a recording in the same fold. Report overall exact match, per-category results, source and held-out subject results, runtime and peak VRAM. Resample subjects rather than question rows for uncertainty estimates. Do not infer improvement from one favorable seed or from masking sensors only at inference.

The 8 GB GPU motivates sequential feature extraction and caching, not loading every candidate together. No memory-fit or throughput measurement was made here. Paper benchmark accuracies were intentionally not used to rank models: NTU action recognition, sensor HAR and CUHK-X exact-match QA are different tasks.

## Release and license notes

These are observed labels, not legal conclusions about competition eligibility. Recheck the selected revision and any separate weight/data terms before importing it into a submission.

| Resource | Observed terms |
|---|---|
| LIMU-BERT and LIMU-BERT-X | MIT repository labels. [Original](https://github.com/dapowan/LIMU-BERT-Public), [X](https://github.com/WANDS-HKUST/LIMU-BERT_Experience). |
| UniMTS | Apache-2.0 on the [author model card](https://huggingface.co/xiyuanz/UniMTS). |
| PRIMUS | BSD-3-Clause-Clear repository label; separate Zenodo weight terms not verified. [Repository](https://github.com/Nokia-Bell-Labs/pretrained-imu-encoders). |
| MotionBERT; PYSKL | Apache-2.0 repository labels. [MotionBERT](https://github.com/Walter0807/MotionBERT), [PYSKL](https://github.com/kennymckormick/pyskl). |
| FoundSkelModel | README says MIT, but actual [LICENSE](https://github.com/wengwanjiang/FoundSkelModel/blob/main/LICENSE) is Apache-2.0. Record the discrepancy and inspect downloaded weight notices. |
| Universal-Skeleton | MIT repository label. [Repository](https://github.com/jidongkuang/Universal-Skeleton). |
| ImageBind | CC-BY-NC 4.0 for code and weights. [Release](https://github.com/facebookresearch/ImageBind). |
| SkateFormer | Research/education-only code and checkpoint terms. [License statement](https://github.com/KAIST-VICLab/SkateFormer#license). |
| TMR | MIT code; dependency/data licenses also apply. [Repository](https://github.com/Mathux/TMR). |
| MAMP; HARNet | Exact applicable weight terms not established in this review; inspect before adoption. |

## Verification limits

Two Liner search-agent calls completed, one covering IMUs and one skeleton encoders. Their outputs were treated as discovery material rather than authoritative specifications. Primary-source checks corrected several potentially misleading simplifications: MotionBERT input semantics, UniMTS's actual 20 Hz loader and default gyro exclusion, clear PRIMUS release evidence, and the difference between released weights and architecture code. Newer USDRL and Universal-Skeleton releases were followed through their paper-linked repositories.

No checkpoint binary was downloaded or executed. Cloud-hosted archive contents, matching state dictionaries, exact checkpoint preprocessing and local accuracy remain untested. Some raw-file requests and Zenodo retrieval failed, so those entries state author-link evidence instead of claiming successful downloads. No model code was changed, training started, competition data uploaded to research services, or competition submission made.
