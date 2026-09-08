# MotionBERT + Emotion V-REx: pre-implementation audit

Branch: codex/joint-set-cardinality-motionbert. Clean base: ca6bd62.

The immediate parent's actual archive stage2_train_hierarchical_aux12_v2.npz has
NO skeleton_encoder or skeleton_contract fields. FeatureSet.load therefore uses
handcrafted skeleton descriptors, not ST-GCN++. We preserve this factual baseline;
the optional ST-GCN++ implementation is present but was not the active parent cache.

Raw input: JSON list of people, keypoints [17,3] XYZ, separate keypoint_scores [17].
H36M order: pelvis, right hip/knee/ankle, left hip/knee/ankle, spine, thorax,
neck/nose, head, left shoulder/elbow/wrist, right shoulder/elbow/wrist.
No physical-unit calibration is established. Audited poses have pelvis XY=0 and
minimum Z=0 in each frame; these are rebased coordinates, not world trajectories.
Zero coordinates are not missing observations. Invalid/nonfinite poses are rejected
by the existing parser. Confidence values in the sampled data are all one.

Optional ST-GCN++ path (src/cuhkx/stgcnpp_features.py): first valid person then
minimum root-relative shoulder-normalized pose distance, reset after >0.5s gap.
H36M17 -> NTU25 duplicates wrists/ankles for eight absent joints. Segment first
spine centering, spine/shoulder rotation, median shoulder scaled to nominal 0.35m
(heuristic). Filename timestamps, 64 bin centers, clipped local 2s contexts
resampled to 100 frames. Inputs [B,1,100,25,3]. Backbone output [B,1,256,25,25]
(100 input frames reduced to 25); mean person/time/joints -> [B,256], padded to
512. Cached per recording [64,512], per question archive [4087,6,64,512].
Encoder eval + requires_grad=False. NTU120 XSub joint checkpoint:
https://download.openmmlab.com/mmaction/pyskl/ckpt/stgcnpp/stgcnpp_ntu120_xsub_3dkp/j.pth
SHA256 267127533fe670f47580ff4ead0eb1de723921011e87007470ffeadbf75bce56.

Format31 receives video [B,6,64,512] and V-JEPA [B,4,32,1024]. Skeleton projection:
LayerNorm(512), bias-free Linear(512,256), LayerNorm(256): 132608 trainable
parameters. Four IV2, four V-JEPA, IMU and Skeleton remain ten retrieval calls.

Verified fixed split: 3270 training / 817 validation. Held-out subjects:
user1,user20,user5,user7. Emotion 646 train / 163 validation. All 50 trials reuse it.

New artifacts will be stored at D:/cuhkx-experiments/joint_set_motionbert_vrex
because C: has only ~1.6 GiB free. Existing archives remain read-only.

Chosen adaptation: use original XY only with one robust segment-wide isotropic
scale and center; no perspective projection or axis inference. Z remains a
separate root-relative 68-d descriptor and never determines XY normalization.
This is a deterministic orthographic XY proxy, not recovered image coordinates.
Frozen pretrained transfer quality must be measured; no guarantee is implied.
