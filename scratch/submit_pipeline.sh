#!/bin/bash
set -e

echo "Exporting TEST states..."
.venv/Scripts/python.exe src/cuhkx/adaptive_clip_graph_experiment.py export-states \
    --evidence artifacts/clip_graph/v2_vjepa_test/parent_evidence_raw.npy \
    --cache artifacts/clip_graph/v2_vjepa_test/test_cache.npz \
    --output artifacts/clip_graph/v2_vjepa_test/states.pkl

echo "Building TEST submission using OOF config..."
.venv/Scripts/python.exe src/cuhkx/adaptive_clip_graph_experiment.py build-submission \
    --states artifacts/clip_graph/v2_vjepa_test/states.pkl \
    --config artifacts/clip_graph/v2_vjepa_oof/config.json \
    --output artifacts/clip_graph/v2_vjepa_test/submission_adaptive.csv

echo "Generating TEST submission without graph..."
.venv/Scripts/python.exe scratch/run_ablations.py  # I will actually copy the sub creation script I used earlier.
