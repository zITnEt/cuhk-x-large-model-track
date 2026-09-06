#!/bin/bash
set -e

# Export train/oof states
echo "Exporting OOF states..."
.venv/Scripts/python.exe src/cuhkx/adaptive_clip_graph_experiment.py export-states \
    --evidence artifacts/clip_graph/v2_vjepa_oof/parent_evidence_raw.npy \
    --cache artifacts/clip_graph/v2_vjepa_oof/train_cache.npz \
    --output artifacts/clip_graph/v2_vjepa_oof/states.pkl

echo "Fitting adaptive graph and performing lambda search..."
.venv/Scripts/python.exe src/cuhkx/adaptive_clip_graph_experiment.py fit-graph \
    --states artifacts/clip_graph/v2_vjepa_oof/states.pkl \
    --output artifacts/clip_graph/v2_vjepa_oof/config.json

echo "Running ablations..."
.venv/Scripts/python.exe scratch/run_ablations.py
