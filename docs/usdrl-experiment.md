# USDRL skeleton experiment

This branch replaces only the skeleton stream of
`experiment/sequence-ctc025-permutation-category-crossattn`. It freezes the
official USDRL DSTE encoder and trains the existing QA head with the parent's
Trial 10 hyperparameters. Training uses five subject-grouped folds and exactly
200 epochs per fold; it performs no hyperparameter search.

The expected author checkpoint is
`Pretrained_weights/checkpoint/ntu120/xsub/ntu120_xs_joint_dste.pth.tar` from
the [FoundSkelModel model zoo](https://github.com/wengwanjiang/FoundSkelModel#model-zoo).
Prepare and verify it locally:

```powershell
python -m cuhkx.usdrl C:\path\to\ntu120_xs_joint_dste.pth.tar `
  --output artifacts/models/usdrl/encoder.pt
```

Build a new cache without modifying the parent feature archive:

```powershell
python -m cuhkx.usdrl_features `
  C:\Users\User\Desktop\cuhk-x-large-model-track\artifacts\features\stage2_train_hierarchical_aux12_v2.npz `
  --output artifacts/features/stage2_train_usdrl.npz --device cuda
```

Run or resume training:

```powershell
python -m cuhkx.usdrl_train --features artifacts/features/stage2_train_usdrl.npz `
  --output artifacts/models/usdrl_cv_5fold_200e
```

The mapping copies missing NTU hand-tip/thumb joints from their wrists and feet
from their ankles. It preserves filename timestamps and refuses to interpolate
across gaps longer than 0.5 seconds. CUHK-X coordinate units are still
unverified, so the nominal 0.35 m shoulder-width scaling is an explicit
experimental assumption.

The parent hyperparameters were selected using these data. Consequently, these
five folds estimate the new encoder under the chosen configuration, but are not
nested cross-validation and should not be described as an unbiased estimate of
the complete model-selection procedure.
