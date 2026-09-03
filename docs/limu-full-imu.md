# Pretrained base_v1 with 12-channel motion context

Active design, updated 2026-09-01 at the user's request: **original pretrained
LIMU-BERT base_v1 plus a trainable 12-channel motion-context branch**.
The default encoder is the already installed UCI checkpoint. No new encoder
pretraining or nine-channel checkpoint is required.

No new training or Kaggle submission is started by these changes. The previously
submitted model, feature archives, trial manifests and submission CSV are preserved.

## Architecture

For each of the five wearables:

```text
acceleration XYZ + gyroscope XYZ (6 channels)
    -> frozen pretrained base_v1 Transformer
    -> 72 features

magnetic XYZ (3)
Euler XYZ -> unwrap radians and divide by pi (3)
quaternion Q0..Q3 -> normalized, sign-continuous (4)
height + pressure (2)
    -> 12 values
    -> trainable Linear(12,72), zero-initialized

add auxiliary residual to the 72 pretrained features
    -> LayerNorm(72)
    -> Linear(72,128) -> GELU -> Linear(128,256)
    -> existing device/query relevance weighting and multimodal QA head
```

Magnetic information is included in the auxiliary branch, as in the previous
submitted model; it does not enter the six-channel pretrained Transformer.
The branch also learns Euler orientation, quaternion orientation, height, and
pressure. Temperature and battery are explicitly excluded.
Its weights are new and need downstream training before they contribute to
predictions. Zero initialization preserves the backbone features initially.

A linear residual commutes with temporal mean pooling. Caching the auxiliary
values lets the downstream head learn this branch without rerunning
the frozen encoder during every training epoch.

## Raw data and preprocessing

The reader recognizes acceleration, gyro, magnetic, Euler, quaternion,
temperature, battery, height, and pressure headers, but the feature contract
retains only the requested motion-context fields. Height and pressure become
zero when absent. Temperature and battery are parsed only to keep the source
files auditable and are not model inputs.

Chinese and English CSV headers are mapped by name, including the shifted battery
column in exports with height and pressure. Unknown headers raise an error.
Timestamps align samples, device identifiers assign wearable positions, and
firmware strings remain metadata; none is treated as a numeric motion channel.

- Acceleration in g is multiplied by `9.80665/9.8`.
- Gyroscope degrees/s are converted to radians/s.
- Magnetic values in microtesla are divided by 100, matching the prior residual branch.
- Euler angles are unwrapped before interpolation, expressed as radians divided by pi.
- Quaternion signs are aligned before duplicate aggregation and normalized after interpolation.
- Height and pressure use fixed divisors 1000 and 100.
- Missing auxiliary values become zeros; they do not discard valid acc/gyro.
- Gaps longer than 0.5 seconds are not interpolated across.

No validation/test statistics are fitted. The existing 20 Hz interpolation,
120-sample maximum context and normalized recording-time video bins are retained.

## Feature format and use

The existing 512-wide modality interface is preserved:

`5 x (72 base_v1 + 12 motion context) + 5 x 2 quality + 82 padding`.

The encoder ID is `original_limu_bert_base_v1_motion_context_v2`.
It has its own preprocessing contract, checkpoint/source hashes and cache keys.
The abandoned base_v2 feature format is rejected, even though its overall width
was also 512. The prior submitted magnetic-only model remains supported separately.

Prepare a new training feature archive with the installed weights:

```powershell
.\.venv\Scripts\python.exe -m cuhkx.limu_full_imu `
  artifacts/features/stage2_train_64w_limu9_skeleton.npz `
  --output artifacts/features/stage2_train_64w_limu_motion_context_v2.npz `
  --checkpoint uci `
  --device cuda
```

The checkpoint option defaults to `uci`; the installed `hhar`, `motion` and
`shoaib` checkpoints are also supported. Loading checks the pinned upstream files
and checkpoint hash and uses strict loading. No special checkpoint manifest is needed.

The equivalent command with separate test source/output paths prepares test
features. Existing archives cannot be overwritten. Interrupted extraction resumes
from contract-specific per-recording caches. The generic Stage 2 head selects the
new projection automatically from the cache encoder ID. A new downstream training
run must use these new caches; the stopped historical search is not restarted.

The obsolete native base_v2 attempt and its audit are archived under
`artifacts/models/limu_full_imu/history/base_v2/`. Its missing-checkpoint condition
does not apply to this active base_v1 implementation.

## Verification

Tests load actual original pretrained base_v1 weights. They verify all six encoder
inputs, the exact 12 requested auxiliary inputs, exclusion of temperature/battery,
auxiliary gradients, cache pooling equivalence, missing magnetic/orientation values,
angle wrapping, quaternion sign invariance, gap handling, the 12-to-72 residual and
72-to-128-to-256 projection, header mappings, feature-archive migration, and rejection
of stale incompatible caches.

Current test results, real-recording inference probes and legacy compatibility
checks are recorded under `artifacts/models/limu_full_imu/`.
