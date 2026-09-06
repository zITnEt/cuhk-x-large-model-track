# Format 30: native ten-stream hierarchical cross-attention

This architecture replaces the active shared QA head. Format-28/29 checkpoints remain
usable only with their historical source; weights are not migrated into this model.

Each of two decoder layers performs candidate self-attention, ten independent
cross-attention operations, four visual-pair fusions, six-modality fusion, and a
residual feed-forward update. Hidden width is 256 with four attention heads.

| Memory branch | Input windows | Projection |
|---|---:|---|
| InternVideo2 Depth / Depth_Color / IR / Thermal | 64 each | 512 to 256 each |
| V-JEPA2 Depth / Depth_Color / IR / Thermal | 32 each | 1024 to 256 each |
| IMU | 64 | LIMU72 + auxiliary residual; five-device pooling |
| Skeleton | 64 | 512 to 256 |

The two visual backbones are fused *after* independent temporal retrieval, first by
physical stream. The resulting Depth, Depth_Color, IR, Thermal, IMU and Skeleton
evidence is fused by a second gate. Both stages condition on candidate and category.
Unavailable branches have exactly zero fusion weight. There is no averaging,
interpolation or duplication of backbone tokens. No sensor temporal Transformer
remains in the head; frozen LIMU-BERT is still used for inertial feature extraction.

Single-choice and multi tasks have four candidate queries. Sequence uses four action
queries at each of 64 output times, with candidate self-attention within each time.
These queries attend to the original native-length memories using the same two
decoder layers. The existing sequence-only residual temporal convolution remains,
followed by action/blank scores and CTC over the 24 orders. It is not an IMU or
skeleton temporal Transformer. Both sequence and ordinary tasks access all ten streams.

## Exact IMU fields and cache

The extra residual is Linear(12,72), initialized to zero. Its inputs in order:
magnetic XYZ / 100; unwrapped Euler XYZ in radians / pi; normalized, sign-continuous
quaternion Q0..Q3; temperature / 100; height / 1000. CSV columns are resolved by
Chinese/English header names. Pressure and battery are not residual inputs.

Each device occupies 96 coordinates: 72 frozen embeddings, 12 auxiliary values,
12 availability fields. Five devices plus ten coverage/gap fields occupy 490 of
the 512 cache coordinates. Missing values are zero with explicit availability.
The encoder ID is `original_limu_bert_uci_orientation_temperature_height_v2`.
Old magnetic-only or incorrectly labeled caches are rejected. Height may be absent
in recordings; the implementation does not invent missing height measurements.

`imu_aux_upgrade` preserves existing frozen 72-D embeddings and coverage/gap fields
exactly, extracting only the twelve named fields onto matching normalized recording
bins. Its unit caches support restarting interrupted extraction. The original
IV2, V-JEPA, skeleton, question, and answer arrays are retained.

```powershell
python -m cuhkx.imu_aux_upgrade artifacts/features/stage2_train_vjepa.npz --output artifacts/features/stage2_train_hierarchical_aux12_v2.npz
python -m cuhkx.hierarchical_experiment --features artifacts/features/stage2_train_hierarchical_aux12_v2.npz
```

This runs one fresh 200-epoch candidate with seed 42, batch size 16, the baseline's
hyperparameters and recorded subject split. It performs no hyperparameter search.
Compared with the old checkpoint, both architecture and effective training batch
size change; this is a combined candidate experiment, not an isolated causal ablation.
Rerunning the identical command resumes the saved epoch. Progress and history include
per-category validation results. The selected checkpoint has evaluation-mode training
and validation prediction ledgers, including option/set/cardinality probabilities
and full sequence window scores and 24-order distributions.
