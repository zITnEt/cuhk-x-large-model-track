# Hierarchical model cross-validation search

## Current training decision

The search was stopped after 16 configurations completed (11 laptop, 5 Kaggle).
Configuration 27 achieved the best pooled out-of-fold accuracy, 62.64%.
The subsequent three-fold 200-epoch job was stopped: final training now uses
`scripts/train_all_data200.py` to fit **one fresh model on all 4,087 labeled
questions for 200 epochs**, with no validation partition. It saves the final
epoch weights and evaluation-mode training predictions under
`artifacts/models/hierarchical_all_data_200e`. The prior CV accuracy remains the
validation evidence; all-data training does not produce a new validation score.

`scripts/analyze_cv_diagnostics.py` builds the cross-validation diagnostic report
from both workers' saved prediction ledgers, including semantic errors, calibration,
count and ordering metrics, learning curves, and hyperparameter associations.

## Historical search setup

Run root: `artifacts/models/hierarchical_cv_20260906`.
The immutable manifest assigns trials 1–25 to Kaggle and 26–50 to laptop.
Each trial uses three identical subject-disjoint folds, 100 epochs per fold,
batch size 16, CTC sequence loss, and fresh weights initialized with seed 42 + fold.
The search samples three learning rates, weight decay, dropout, and modality dropout.
The four legacy Drop-DTW parameters are fixed and inactive for CTC.

Run `scripts/start_hierarchical_cv.ps1` to resume the laptop worker. It checks
the existing process before starting another one and runs the frozen source
under the run root's `runtime` directory. Do not edit that snapshot: hashes are
verified against the manifest. Each epoch saves model, optimizer, and RNG states.

Each fold stores `history.jsonl`, `resume.pt`, `selected.pt`, deterministic
training and validation prediction ledgers, and `statistics.json`. Ledgers include
answer distributions, multi option/cardinality predictions, sequence window logits
and probabilities, and all 24 order scores/probabilities. Statistics include
accuracy, NLL, Brier score, and confusion counts by category and subject. Epoch
history includes training losses, gradient norms, clipping frequency, evaluation-mode
train/validation accuracy, GPU peak allocation, learning rates, and elapsed time.
The trial summary combines all three held-out folds. Its accuracy is a tuning
score, not an unbiased estimate after selecting the best of 50 configurations.

The earlier single-split run remains preserved at epoch 132 under
`artifacts/models/hierarchical_aux12_20260905`; it is not used to initialize CV.

Kaggle dataset and notebook packages are prepared under this run root but the
upload was initially blocked by automatic approval review. The user explicitly
approved the derived feature cache and code upload on September 6, and the private
dataset upload succeeded. Notebook version 1 was launched and Kaggle reported
RUNNING. See `kaggle-launch.json` in the run root for the notebook and dataset IDs. The notebook limits each session to 10 hours and saves
resumable checkpoints; remaining trials require transferring these outputs into
the next session. No automatic Kaggle session relaunch is configured yet.
