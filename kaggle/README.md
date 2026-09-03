# Kaggle training workspace

The current nine-axis LIMU-BERT experiment is prepared in `limu9-training/`:
25 trials of 100 epochs on Kaggle, matched to 25 distinct laptop trials, then
200 additional epochs for the winner and one validated competition submission.
See [the runbook](../docs/limu9-distributed-search.md) for status, approval boundaries,
checkpoint resuming, and exact source/feature contracts.

For the original LIMU-BERT installation alone, use the standalone notebook in
`limu-bert-setup/` and the private `zafarnematov/original-limu-bert-encoders`
dataset. Its small bundle includes only public upstream model code and weights;
it excludes competition features and the broader project source. Prepare it
with `python scripts/prepare_limu_kaggle.py`. See
[the installation guide](../docs/limu-bert-setup.md).

The Stage 2 upload below additionally exports derived competition features and
requires explicit authorization for that upload. It was not performed as part
of the standalone LIMU-BERT installation.

This folder publishes a private Kaggle dataset and a private GPU notebook for
training the Stage 2 temporal/query head. The four visual modalities share the frozen
official four-layer UniVTG temporal encoder; IMU and skeleton each have a separate
trainable single-layer temporal encoder. One two-layer query decoder remains shared across all answer
categories. All training code comes from the local source archive, not a second
notebook implementation. The uploaded dataset contains only:

- `cuhkx_project.tar.gz`: project source, packaging metadata, and pinned original
  LIMU-BERT inference code plus four official encoder checkpoints and MIT license;
- `stage2_train_64w_imu_skeleton.npz`: derived train features;
- `univtg_model_best.ckpt`: official UniVTG CLIP-B/32 checkpoint pretrained on 4M
  temporal annotations, verified by SHA-256 before publication and loading.

New source builds use one temporal layer per group as of September 1, 2026.
Rebuild the source archive before using the updated verification notebook; existing
uploaded bundles and source-pinned LIMU experiments are unchanged. New notebook
checkpoint filenames include the temporal depth. Existing three-layer checkpoints
remain readable for inference, but using one layer requires fresh head training.

Raw competition media, `.env`, Kaggle credentials, Hugging Face credentials,
test answers, and generated submissions are never included.

## Publish or update

From PowerShell at the repository root:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\publish_kaggle.ps1
```

The script creates or versions the private asset dataset and then pushes the
notebook. Kaggle starts a lightweight verification run automatically.
Verification checks the six-modality ordering, frozen four-layer UniVTG path,
trainable sensor gradients, forward/backward execution, and records the model source SHA-256 in
`/kaggle/working/architecture_verification.json`. It does not start a training search.
Keep `RUN_TRAINING = False` when publishing architecture-only changes.

The notebook also verifies all four original LIMU-BERT checkpoints offline and
writes `/kaggle/working/limu_bert_verification.json`. This installs pretrained
encoders for future experiments; the current handcrafted IMU cache is unchanged.
Run `scripts/setup_limu_bert.ps1` and `python scripts/setup_univtg.py` locally before publishing. To prepare upload
files without contacting Kaggle, use `scripts/publish_kaggle.ps1 -StageOnly`;
files are staged under `artifacts/kaggle-upload/`.
See [the installation guide](../docs/limu-bert-setup.md) for Python usage and input
requirements. API access errors stop publication without creating duplicate
datasets, and an active notebook run is not overwritten.

Checkpoint format 28 requires head retraining for the frozen UniVTG visual encoder. Existing cached
features can be reused, and checkpoint output filenames include the format version so old
heads are not overwritten or reused accidentally.

## Start a full training run

Open the private notebook on Kaggle, change `RUN_TRAINING = False` to `True`,
and save a new version with GPU enabled. The run performs:

1. 50 uniformly sampled hyperparameter trials for 50 epochs each;
2. selection of the best subject-disjoint validation trial;
3. 200-epoch retraining of that selected trial;
4. export of the search and final `.pt` checkpoints under `/kaggle/working`.

The notebook uses a T4 rather than a P100 because current default Kaggle
PyTorch images do not include working Pascal (`sm_60`) kernels.
