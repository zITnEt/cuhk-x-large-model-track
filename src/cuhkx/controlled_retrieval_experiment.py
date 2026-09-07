"""Prepare/run configuration 27 with shared retrieval, pairwise CTC, and larger count MLP."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .hierarchical_cv_search import source_hashes
from .hierarchical_head import SharedCategoryMISTHead
from .limu_search import atomic_json, sha256_file
from .stage2_head import HEAD_FORMAT_VERSION, subject_from_path

DEFAULT_OUTPUT = Path("artifacts/models/shared_retrieval_pairwise_multi_mlp_config27")
DEFAULT_BASELINE = Path("artifacts/models/hierarchical_cv_20260906/manifest.json")
DEFAULT_FEATURES = Path("artifacts/features/stage2_train_hierarchical_aux12_v2.npz")


def parameter_report():
    # Count the current model, and reconstruct only the replaced Format-30 modules.
    with torch.random.fork_rng(devices=[]):
        model = SharedCategoryMISTHead(512, 6)
        old_phi = torch.nn.Sequential(torch.nn.Linear(257, 64), torch.nn.Linear(64, 64))
        old_rho = torch.nn.Sequential(
            torch.nn.LayerNorm(128), torch.nn.Linear(128, 64), torch.nn.Linear(64, 4)
        )

    def count(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    per_mha = count(model.query_decoder[0].cross_attention[0])
    reduction = (10 - 4) * len(model.query_decoder) * per_mha
    old_mlp = count(old_phi) + count(old_rho)
    new_mlp = count(model.multi_cardinality_phi) + count(model.multi_cardinality_rho)
    total = count(model)
    return {
        "format30_parameters": total + reduction - (new_mlp - old_mlp),
        "format31_parameters": total,
        "cross_attention_parameters_per_module": per_mha,
        "unique_cross_attention_per_block": 4,
        "unique_cross_attention_total": 8,
        "attention_parameter_reduction": reduction,
        "old_cardinality_parameters": old_mlp,
        "new_cardinality_parameters": new_mlp,
        "cardinality_parameter_increase": new_mlp - old_mlp,
        "net_parameter_change": new_mlp - old_mlp - reduction,
    }


def prepare(baseline_path: Path, features_path: Path, output: Path):
    if (output / "manifest.json").exists() or (output / "runtime").exists():
        raise FileExistsError(
            "Prepared experiment exists; use run to resume or choose a new output"
        )
    baseline = json.loads(baseline_path.read_text())
    matches = [t for t in baseline["trials"] if t["id"] == 27]
    if len(matches) != 1 or len(baseline["folds"]) != 3:
        raise ValueError("Expected configuration 27 and its three original CV folds")
    if sha256_file(features_path) != baseline["features_sha256"]:
        raise ValueError("Feature archive differs from the configuration-27 baseline")
    with np.load(features_path, allow_pickle=False) as cache:
        ids = cache["qa_ids"].astype(str)
        subjects = np.array([subject_from_path(p) for p in cache["paths"].astype(str)])
    coverage = np.zeros(len(ids), dtype=int)
    for split in baseline["folds"]:
        mask = np.isin(ids, split["qa_ids"])
        if (
            mask.sum() != len(split["qa_ids"])
            or not mask.any()
            or mask.all()
            or set(subjects[mask]) != set(split["subjects"])
            or set(subjects[mask]) & set(subjects[~mask])
        ):
            raise ValueError("Baseline fold identifiers/subjects are inconsistent or leak")
        coverage += mask
    if not np.all(coverage == 1) or len(set(ids)) != len(ids):
        raise ValueError("Baseline folds must cover every question exactly once")
    trial = deepcopy(matches[0])
    trial["worker"] = "laptop"
    trial["hyperparameters"]["sequence_pairwise_loss_weight"] = 0.1
    manifest = {
        key: deepcopy(baseline[key])
        for key in ("seed", "epochs", "batch_size", "features_sha256", "folds")
    }
    manifest.update(
        trials=[trial],
        source_sha256=source_hashes(),
        head_format_version=HEAD_FORMAT_VERSION,
        sequence_decoder="ctc",
        initialization="fresh_seed_plus_fold_no_checkpoint_warm_start",
        baseline_manifest_sha256=sha256_file(baseline_path),
        comparison="Only shared retrieval, pairwise CTC auxiliary (0.1), expanded cardinality MLP",
        selection_note="Same best-epoch selection as baseline; CV is a tuning score.",
    )
    output.mkdir(parents=True, exist_ok=True)
    runtime = output / "runtime/cuhkx"
    runtime.mkdir(parents=True)
    for source in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(source, runtime / source.name)
    assert {p.name: sha256_file(p) for p in runtime.glob("*.py")} == manifest["source_sha256"]
    atomic_json(output / "manifest.json", manifest)
    atomic_json(output / "parameter_report.json", parameter_report())
    atomic_json(output / "inputs.json", {"features": str(features_path.resolve())})
    print(
        f"Prepared configuration 27, {manifest['epochs']} epochs/fold, 3 folds. "
        "No training started."
    )
    print(json.dumps(parameter_report(), indent=2))


def run(output: Path):
    manifest = json.loads((output / "manifest.json").read_text())
    if (
        manifest.get("head_format_version") != HEAD_FORMAT_VERSION
        or len(manifest["trials"]) != 1
        or manifest["trials"][0]["id"] != 27
    ):
        raise ValueError("Expected a prepared Format-31 configuration-27 experiment")
    inputs = json.loads((output / "inputs.json").read_text())
    env = dict(os.environ, PYTHONPATH=str((output / "runtime").resolve()))
    subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "cuhkx.hierarchical_cv_search",
            "run",
            "--features",
            inputs["features"],
            "--manifest",
            str((output / "manifest.json").resolve()),
            "--output",
            str((output / "laptop").resolve()),
            "--worker",
            "laptop",
        ],
        env=env,
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--baseline-manifest", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.baseline_manifest, args.features, args.output)
    else:
        run(args.output)


if __name__ == "__main__":
    main()
