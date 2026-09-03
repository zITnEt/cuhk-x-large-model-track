# Optional pretrained ST-GCN++ skeleton encoder

Implemented 2026-09-01. The existing handcrafted extractor, feature archives and
selected QA checkpoint remain unchanged. This is an optional experiment, not a
replacement production model or a demonstrated accuracy improvement.

## What changes

The frozen NTU120 XSub **joint-only** ST-GCN++ backbone produces 256-dimensional
features for successive local skeleton windows. These replace only modality 5
(Skeleton) in a new six-stream archive. Video, text, IMU, labels, row order and
question-specific window counts are preserved. The existing skeleton projection,
temporal Transformer, shared query decoder, multi-set likelihood and Drop-DTW
sequence decoder are retained and the QA head is retrained.

`src/cuhkx/stgcnpp.py` implements only the active upstream checkpoint configuration
using PyTorch, without MMCV, MMAction or an old PYSKL environment. It preserves
parameter names and tensor operations. The official pretrained backbone has
1,387,724 parameters. Loading verifies the complete checkpoint checksum, uses
`weights_only=True`, removes only the two original classification-head tensors,
and loads **all** backbone tensors with `strict=True`.

- [PYSKL source](https://github.com/kennymckormick/pyskl), pinned revision
  `f2bf3a6b08e2e8dec744692d64efdb187fd6719a`.
- [Matching model/config](https://github.com/kennymckormick/pyskl/blob/f2bf3a6b08e2e8dec744692d64efdb187fd6719a/configs/stgcn%2B%2B/stgcn%2B%2B_ntu120_xsub_3dkp/j.py).
- [Official checkpoint](https://download.openmmlab.com/mmaction/pyskl/ckpt/stgcnpp/stgcnpp_ntu120_xsub_3dkp/j.pth),
  5,956,377 bytes; SHA256
  `267127533fe670f47580ff4ead0eb1de723921011e87007470ffeadbf75bce56`.
- Source license retained in [licenses/pyskl.txt](licenses/pyskl.txt).
  Dataset and checkpoint terms still require separate review for the intended use.

## Input adaptation and limits

Input is H36M17 **XYZ**, not image coordinates or confidence. Body joints map by
anatomical meaning to NTU25; missing hands/tips/thumbs duplicate wrists, and feet
duplicate ankles. These eight NTU entries are explicitly recorded as imputed.
They cannot supply finger, grasp or toe information absent from the source.

Normalization uses the first segment's spine center and PYSKL-style spine-to-Z,
shoulder-to-X rotations. It preserves subsequent motion relative to that first
pose rather than recentering every frame. The export may already have removed
world translation; this process does not recover it. Rotations handle opposite
directions without reflections and zero-valued coordinates are not mistaken for
missing joints.

**Source physical units remain unverified.** `--shoulder-width 0.35` scales median
shoulder width to 0.35 nominal metres. This is an explicit initial transfer
heuristic, not a calibrated measurement or upstream preprocessing default.
Changing it creates a different cache contract and requires head retraining.

The first valid person starts a track; later frames choose the closest
root-relative, scale-normalized body pose. Selection resets across long gaps.
Without reliable person IDs or world coordinates this is a continuity heuristic,
not guaranteed identity tracking. People are never concatenated into one clip.
One person is sent through the VC-normalized backbone: this is mathematically
equivalent to duplicating that person into the checkpoint pipeline's two slots
and averaging, with minor floating-point accumulation differences.

## Temporal features and cache safety

- Parse timestamps before discarding invalid poses, so missing initial/final
  frames do not compress the observed filename timeline. Unparseable or duplicate
  timestamps fail explicitly. Absolute alignment to the video clock remains
  unverified; normalized recording-time centers are used.
- Split at gaps exceeding `--max-gap-seconds 0.5`. Do not interpolate across those
  gaps. Segments with fewer than two valid poses provide no motion token.
- Encode overlapping centered windows, clipped at segment boundaries. Context
  is the smaller of `--context-seconds 2.0` and half the segment span, allowing
  different local contexts even in short recordings.
- Interpolate each local context to the checkpoint's 100-frame input. This is
  sampling adaptation, not additional motion observations; context duration and
  speed sensitivity need evaluation.
- Pool time/joints **within each local window**, never over the entire recording
  and repeat that embedding. Store 256 features followed by 256 zeros to preserve
  the existing 512-wide archive layout and normalization path.
- An all-zero token means unavailable evidence. New ST-GCN++ heads mask these
  intervals inside the skeleton temporal Transformer, decoder cross-attention,
  sequence fusion and sequence-clustering diagnostics. Entirely empty masked
  sequences use a temporary zero sentinel internally to avoid NaNs.
- Per-recording extraction caches include the encoder/checkpoint/source hashes,
  preprocessing options, absolute recording path, window count and file
  name/size/mtime signatures. File content changes that preserve both size and
  mtime require removing the corresponding generated cache directory manually.
- Encoder/contract metadata travels into the QA checkpoint. Prediction rejects
  old handcrafted-skeleton heads, mismatched preprocessing contracts and missing
  trained heads. Old archives without new fields retain handcrafted behavior.

## Commands (PowerShell, from the project root)

The existing Stage 2 environment already includes the required PyTorch/NumPy
dependencies. Downloading weights is the only network operation; dataset files
stay local.

```powershell
.venv/Scripts/python.exe scripts/setup_stgcnpp.py

.venv/Scripts/python.exe -m cuhkx.stgcnpp_features `
  artifacts/features/stage2_train_64w_limu9_skeleton.npz `
  --output artifacts/features/stage2_train_64w_limu9_stgcnpp.npz `
  --device cuda --batch-size 16

.venv/Scripts/python.exe -m cuhkx.stgcnpp_features `
  artifacts/features/stage2_test_64w_limu9_skeleton.npz `
  --output artifacts/features/stage2_test_64w_limu9_stgcnpp.npz `
  --device cuda --batch-size 16
```

The extractor refuses to overwrite its input or an existing completed output.
Interrupted extraction reuses its `_units` directory when rerun with the same
options and output path. Keep the same preprocessing for train/test. Do not
reuse an existing action-change target cache or source-pinned search manifest
without rebuilding its feature identity for the new archive.

For the bounded paired pilot, keeping the selected model's subject split and
hyperparameters but initializing **both** QA heads freshly:

```powershell
.venv/Scripts/python.exe scripts/run_stgcnpp_pilot.py `
  --features artifacts/features/stage2_train_64w_limu9_skeleton.npz `
  --parent artifacts/models/limu9_search/extension/final/final_200e.pt `
  --manifest artifacts/models/limu9_search/extension/final/winner_manifest.json `
  --output artifacts/models/stgcnpp/pilot-NEW-RUN `
  --epochs 5 --recordings-per-group 2
```

Sampling is deterministic by source/subject and retains every question for each
selected recording. No validation subjects are used for training or adaptation.
The script refuses to overwrite an existing pilot directory. Its checkpoints
are marked `pilot_only`; they do not replace `final_200e.pt`.

After the pilot, use the normal Stage 2 `train-head` command on the new full
archive, with a controlled budget matched to the baseline. A serious comparison
also needs preprocessing-only and random-initialized encoder controls, multiple
seeds and per-category results; the frozen encoder alone cannot resolve object
identity or infer missing finger movements.

## Verification

Focused tests cover the anatomical mapping, scale/translation normalization,
timestamp gaps, temporal masking and gradients, preserving other cache streams,
per-recording cache reuse, strict real-checkpoint loading, varying local features,
QA training/save/prediction and rejection of incompatible old checkpoints.
An optional test compares the port numerically with the downloaded pinned
upstream class definitions at 24 and 100 frames; no MMCV installation is needed.

Real-recording smoke results are saved in
`artifacts/research/stgcnpp-smoke-20260901.json`. Both HAU and HARn examples yielded
64 finite, varying tokens. Measured PyTorch allocated peak GPU memory was about
190 MiB with batch size 16 (not total driver/process VRAM). These checks establish
execution correctness, not accuracy improvement.

### Initial paired pilot (2026-09-01)

`artifacts/models/stgcnpp/pilot-20260901/result.json` records a run on 72 recordings
(two per source/subject group), retaining 202 questions: 156 training and 46
validation questions. Both arms used five epochs, seed 42, the parent's fixed
hyperparameters and subject partition, fresh QA-head initialization, and the
best validation checkpoint within that small budget.

| Held-out exact match | Existing descriptors | Frozen ST-GCN++ |
|---|---:|---:|
| Overall | 11/46 (23.91%) | 11/46 (23.91%) |
| Multi | 1/8 | 1/8 |
| Sequence | 0/5 | 0/5 |

The extraction phase took about 96 seconds; each five-epoch head fit took a few
seconds. This tiny, short-training pilot establishes that both arms run. It
**does not show an accuracy gain** and is not comparable with the selected
full-data, long-trained checkpoint's 63.98%. No production checkpoint, baseline
archive or submission was replaced. Full-data extraction/training and a serious
paired accuracy comparison have not been run.
