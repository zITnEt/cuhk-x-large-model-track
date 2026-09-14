# Multi-resolution Combination-probability fusion

Branch: `codex/multi-resolution-combination-probability-fusion`

Direct parent: `codex/multi-combination-probability-fusion` at `e8457a5`.

This is a controlled child experiment. It retains the parent's Multi
Combination-probability mixture, task heads, losses, V-JEPA path, sensors,
category conditioning, and decoder depth. Its two intentional input changes are:

1. InternVideo2 evidence is retrieved at 64, 16, and 8 evenly distributed
   windows, with four frames encoded per window.
2. All option, Multi-combination, and Sequence queries come from the new
   `caption_ensemble_v2` text cache.

## Decoder structure

Each decoder block makes 18 cross-attention calls:

- 12 InternVideo2 calls: four physical visual modalities at 64, 16, and 8 windows;
- 4 V-JEPA calls: four physical visual modalities at 32 native windows;
- 1 IMU call and 1 skeleton call.

The calls retain the parent's backbone-level weight sharing. All 12 InternVideo2
calls use one cross-attention module; all four V-JEPA calls use another; IMU and
skeleton each use their own. Thus, there are 18 calls but four unique
cross-attention parameter sets per block.

For each visual modality, `EvidenceFusion(count=3)` first combines its 64-, 16-,
and 8-window InternVideo2 evidence. The existing `EvidenceFusion(count=2)` then
combines that result with the matching V-JEPA evidence. The resulting four visual
vectors join IMU and skeleton in the unchanged six-way `EvidenceFusion`.
Availability is masked exactly at both fusion stages. The existing positional
encoding maps every resolution to the same complete-clip recording clock.

Diagnostics expose `resolution_weights`, `pair_weights`, and `modality_weights`.
The architecture checkpoint format is 32 and records
`iv2_resolutions=(64,16,8)` plus `iv2_resolution_fusion=evidence_fusion_v1`.

## Preparing aligned features

The merger is non-destructive. The 64-window input is authoritative for sensors,
V-JEPA, labels, and text. It must declare `text_prompt_version=caption_ensemble_v2`.
The 16- and 8-window inputs supply only their four InternVideo2 timelines. The
script checks QA IDs, row order, recording paths, categories, answers, modality
availability, tensor shapes, and the query version.

```powershell
python scripts/prepare_multi_resolution_features.py `
  --source-64 caption_v2_64.npz `
  --source-16 iv2_16.npz `
  --source-8 iv2_8.npz `
  --output stage2_train_64_16_8_caption_v2.npz
```

The result adds `iv2_video_16`, `iv2_video_8`, and a hashed
`iv2_resolution_contract` to the 64-window cache. Training and inference reject a
cache that lacks either resolution or the caption-v2 queries.

## Controlled CV experiment

Create a five-fold, 300-epoch manifest from the completed parent's Trial-8
manifest. This preserves the exact folds, examples, batch size, random seed, and
hyperparameters while updating feature and source hashes:

```powershell
python scripts/prepare_multi_resolution_cv5_manifest.py `
  --parent-manifest parent_manifest.json `
  --features stage2_train_64_16_8_caption_v2.npz `
  --output manifest.json
```

Then use the unchanged resumable runner:

```powershell
python -m cuhkx.hierarchical_cv_search run `
  --features stage2_train_64_16_8_caption_v2.npz `
  --manifest manifest.json `
  --output run `
  --worker laptop
```

No training is started by this implementation commit.
