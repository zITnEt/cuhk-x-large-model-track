# Format31 holdout search — 2026-09-07

Requested campaign: 25 laptop configurations and 25 different Kaggle configurations,
100 epochs each, followed by one fresh 200-epoch model trained on all 4,087 questions.
No cross-validation, no test inference or submission, and no early stopping.

The frozen manifest and runtime are in `artifacts/models/format31_holdout_20260907`.
The model has 6,560,775 trainable parameters. It uses shared retrieval attention within
each visual backbone, the expanded multi cardinality MLP, and CTC plus expected-time
pairwise sequence loss with fixed weight 0.1.

## Split and search

One fixed subject-disjoint split is used for all configurations. Whole-subject subsets
are ranked by proximity to 20% of questions, then category balance. No model results
are used to choose the split. Validation subjects are user1, user20, user5 and user7.
There are 3,270 training questions and 817 validation questions. No subjects or
recordings overlap. All six categories occur in both partitions.

| Category | Training | Validation |
|---|---:|---:|
| combination | 630 | 160 |
| emotion | 646 | 163 |
| multi | 646 | 163 |
| object_interaction | 107 | 26 |
| sequence | 246 | 62 |
| single | 995 | 243 |

Sampling seed 20260907 produces 50 unique configurations, assigned 1–25 to Kaggle
and 26–50 to the laptop. Model initialization uses seed 42 for every configuration.

| Hyperparameter | Distribution |
|---|---|
| classification learning rate | log-uniform 0.00003–0.0003 |
| multi learning rate | log-uniform 0.0001–0.001 |
| sequence learning rate | log-uniform 0.0001–0.001 |
| weight decay | log-uniform 0.0001–0.05 |
| dropout | uniform 0.05–0.30 |
| modality dropout | uniform 0.05–0.30 |

Batch size is 16. Feature and source SHA256 hashes are checked before training.
The narrower classification learning-rate range reflects poor results at high rates
in the previous search; all other architectural settings remain fixed.

## Selection, statistics and recovery

Each configuration trains all 100 epochs and retains its best validation checkpoint.
After all 50 results have matching provenance and 100 completed epochs, select the
highest validation exact accuracy, breaking ties by lower validation NLL, then trial ID.
This maximum is a tuning result, not an unbiased generalization estimate.

The final model is freshly initialized with the selected hyperparameters, uses an
empty validation mask and all training questions, and retains epoch 200. It does not
initialize from a holdout checkpoint. Its training accuracy is not validation accuracy.

Each epoch saves train/evaluation metrics by category, validation metrics, loss
components including separate CTC and pairwise terms, learning rates, elapsed time,
GPU peak allocation and best epoch. An atomic checkpoint saves optimizer and RNG
state for interruption recovery. Completed configurations retain the selected model
and complete histories; obsolete optimizer checkpoints are removed to save disk.

Each selected model also exports predictions for every training and validation
question with dropout disabled: IDs, subjects, recordings, categories, answers,
available modalities, answer probabilities, multi option/cardinality scores and
sequence window/action/blank scores plus all 24 order probabilities. Summaries include
exact accuracy, NLL, Brier score and answer confusion counts overall, by category and
by subject. The final all-data model exports equivalent training-only diagnostics.

The private Kaggle runtime bundle reuses the previously uploaded feature dataset.
`scripts/run_holdout_campaign.py` can supervise 10-hour Kaggle sessions, download
results, upload resumable state and continue. It waits for both workers before the
single all-data refit. It uses hidden child processes and does not add Windows tasks.
The laptop must remain awake for local training and supervision.

Launch status: the user explicitly approved the private Kaggle upload. Runtime dataset
creation and notebook version 1 submission succeeded; Kaggle reports RUNNING.
The windowless supervisor is attached to the existing laptop launcher PID 489000
(supervisor launcher PID 500256), avoiding duplicate local training. See `launch.json`,
`campaign_status.json`, `supervisor.log` and `laptop.log` under the experiment directory
for the current state. The notebook is `zafarnematov/cuhkx-format31-holdout-search-20260907`.

## Laptop stability repair

The original laptop worker exhausted CUDA memory while keeping the complete dataset
on GPU. A subsequent activation-offload workaround also failed while system RAM was
under pressure. Both workarounds have been replaced by disk-backed batch streaming
in `scripts/holdout_streaming.py` and `scripts/run_holdout_memory_safe.py`.

Feature arrays are extracted in bounded chunks into private float32 memory-mapped
files. The original validation and recording-level V-JEPA propagation still run.
Normalization uses the original CUDA implementation in batches, preserving packed
IMU fields. Normalized arrays are also disk-backed; category selection remains lazy,
and only the requested batch is copied to CUDA. Windows may cache these files in
available RAM and reclaim the cache as needed. The worker limits PyTorch allocation
to 65% of GPU capacity. No precision, batch-size, model, loss or optimizer changes are
introduced. The frozen training sources and manifest are preserved, while
`execution_adapter.json` records the adapter hash separately.

The new supervisor is implemented in `scripts/holdout_supervision.py`. A Windows
exclusive lock prevents duplicate supervisors. Every worker attempt gets a separate
log under `attempt_logs`; the old `laptop.log` is historical. Local status updates
every 20 seconds, independently of remote polling and downloads. Transient CUDA
failures receive at most two retries without checkpoint progress and at most 20
attempts in one supervisor session. Other errors remain visible as `needs_attention`
while Kaggle monitoring continues. The same controller handles the final all-data
refit, which still requires all 50 completed results. The supervisor prevents system
idle sleep while active without changing persistent Windows power settings.

Current status and the active log path are in `campaign_status.json`; historical
resource/status snapshots are in `supervision_history.jsonl`. Check the current
status file rather than stale launcher PIDs recorded earlier in this document.

Validation: ten tests cover exact streamed feature values and normalization, packed
IMU preservation, identical outputs and gradients in all three real model heads,
bounded retries, stale-log isolation, exclusive locking, unique search points,
subject disjointness and the requirement for 50 completed results before refitting.
