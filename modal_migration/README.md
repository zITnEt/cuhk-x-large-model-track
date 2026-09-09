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

Run `modal deploy modal_migration/app.py` to build the environment, then
`modal run --detach modal_migration/app.py` after both transfer files are present.
Outputs live under `/run/experiment` in the volume. Never restart local training
as part of remote recovery. Check for an existing Modal call before launching one.
