# Modal migration

The user authorized moving the existing training to Modal and explicitly approved
uploading its source, cached features, labels, and checkpoint. Local training was
stopped after trial 0, epoch 92. The local hourly restart monitor is paused.

`pack.py` packages the tested source snapshot from implementation commit
`7045176bbe959e7b50b8a8dc0c75738467996e24`, its test evidence and preflight,
the original feature archives and normalized banks, labels, and trial 0 state.
It writes a SHA-256 manifest for every transferred file. It does not include
credentials or raw videos. Do not rerun packaging against changed training sources.

`app.py` verifies that manifest before execution and independently checks source
hashes against the original test evidence. The source snapshot retains its original
commit identity for checkpoint provenance; the adapter itself has separate Git
history. No model, optimizer, split, hyperparameter, epoch count, batch size, or
selection rule is changed. Linux flock and a no-op Windows sleep inhibitor replace
the Windows launcher controls. A checkpoint-path alias allows the real encoder
test to execute on Linux. All 66 active tests must pass there before training.

The Modal function uses one L40S (the user requested a faster GPU), PyTorch 2.5.1, NumPy 1.26.4, pandas 2.3.3, and
Python 3.12. Each epoch commits the checkpoint and diagnostics to the persistent
`cuhkx-motionbert-vrex` volume. The function permits one container and retries
from existing checkpoints. GPU/OS changes can cause floating-point differences;
this is continuation of the same experiment, not a bitwise-identical trajectory.

## Fresh single-answer scorer campaign

The current adapter runs `single-answer-mlp64-v1` with independent
LayerNorm(256), Linear(256,64), GELU, Dropout, Linear(64,1) scorers for single,
emotion, combination and object_interaction. The identical scorer commit is also
applied to `experiment/joint-set-cardinality`. Multi and sequence scorers retain
their previous architecture. All trials initialize fresh; old linear-scorer
weights are never resumed in this campaign.

After local tests and commits, `prepare_restart.py` creates the small source/config
bundle. Upload both `single-answer-mlp64-v1.tar` and its manifest to the existing
volume. The verified original inputs remain under `/run`; updated source and
outputs live under `/campaigns/single-answer-mlp64-v1`. The path-only cache contract
adapter preserves the original Windows checkpoint location while checking all
semantic fields and file checksums in the remote preflight.

Deploy `modal_migration/app.py`, then spawn its deployed `train` function as a
server-side call so it continues independently of the local client. Check for an
existing active call first. Never restart local training during remote recovery.

## Preserved models

`preserve_models.py` keeps an append-only, checksum-addressed archive at
`D:/cuhkx-model-registry`. `registry.json` contains original and archived checkpoint
paths, embedded hyperparameters when readable using restricted loading, and
configuration/manifest contents. Old blobs and timestamped catalogs are retained.
Synthetic test fixtures and feature arrays are excluded. The original V-JEPA2
Format-30 all-data 200-epoch model is retained there as well as in its original
`artifacts/models/hierarchical_all_data_200e/final_200e.pt` location.
