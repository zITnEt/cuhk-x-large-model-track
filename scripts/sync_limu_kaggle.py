"""Collect completed Kaggle trials and prepare (but never publish) a resume payload."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import torch

from cuhkx.limu_search import atomic_json, sha256_file, validate_completed

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/models/limu9_search"
KERNEL = "zafarnematov/cuhkx-limu9-distributed-search"
KAGGLE = ROOT / ".venv/Scripts/kaggle.exe"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-resume", action="store_true")
    parser.add_argument("--run-root", type=Path, default=RUN)
    parser.add_argument("--staging", type=Path, default=ROOT / "artifacts/kaggle-limu9-training")
    args = parser.parse_args()
    run = args.run_root.resolve()
    manifest = json.loads((run / "limu9_experiment.json").read_text())
    expected_trials = {t["trial"] for t in manifest["trials"] if t["worker"] == "kaggle"}
    status = subprocess.run(
        [str(KAGGLE), "kernels", "status", KERNEL], check=True, capture_output=True, text=True
    ).stdout
    if "RUNNING" in status or "QUEUED" in status:
        raise RuntimeError("Kaggle is still active; do not overwrite or resume its notebook")
    if not any(value in status for value in ("COMPLETE", "ERROR", "CANCEL")):
        raise RuntimeError(f"Unexpected Kaggle state: {status}")
    download = run / "kaggle_download"
    subprocess.run(
        [
            str(KAGGLE),
            "kernels",
            "output",
            KERNEL,
            "-p",
            str(download),
            "--force",
            "--quiet",
            "--file-pattern",
            r".*(trial_[0-9]+\.pt|trial_[0-9]+_fold_[0-9]+\.pt|search_resume\.pt|search_progress\.json|training_launch\.json)$",
        ],
        check=True,
    )
    destination = run / "kaggle"
    destination.mkdir(parents=True, exist_ok=True)
    for path in download.rglob("trial_*.pt"):
        if "_fold_" in path.stem:
            completed = torch.load(path, map_location="cpu", weights_only=True)
            if (
                completed.get("experiment_id") != manifest["experiment_id"]
                or completed.get("trial") not in expected_trials
                or not 1 <= int(completed.get("fold", 0)) <= int(manifest.get("folds", 1))
            ):
                raise ValueError(f"Unexpected Kaggle fold checkpoint: {path.name}")
            target = destination / path.name
            if target.exists() and sha256_file(target) != sha256_file(path):
                raise ValueError(f"Conflicting completed fold: {path.name}")
            shutil.copy2(path, target)
            continue
        match = re.fullmatch(r"trial_([0-9]+)\.pt", path.name)
        if not match or int(match[1]) not in expected_trials:
            raise ValueError(f"Unexpected Kaggle trial: {path.name}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        validate_completed(checkpoint, manifest)
        if checkpoint["search"]["best_trial"] != int(match[1]):
            raise ValueError("Checkpoint filename and trial ID disagree")
        target = destination / path.name
        if target.exists() and sha256_file(target) != sha256_file(path):
            raise ValueError(f"Conflicting completed trial: {path.name}")
        shutil.copy2(path, target)
    resume_files = list(download.rglob("search_resume.pt"))
    if len(resume_files) == 1:
        resumed = torch.load(resume_files[0], map_location="cpu", weights_only=True)
        if resumed["experiment_id"] != manifest["experiment_id"]:
            raise ValueError("Kaggle resume state has a different experiment ID")
        if resumed["trial"] not in expected_trials:
            raise ValueError("Kaggle resume state has an unexpected trial index")
        shutil.copy2(resume_files[0], destination / "search_resume.pt")
    for path in download.rglob("search_progress.json"):
        shutil.copy2(path, destination / path.name)
    complete = sum(
        re.fullmatch(r"trial_[0-9]+\.pt", path.name) is not None
        for path in destination.glob("trial_*.pt")
    )
    print(json.dumps({"completed_kaggle_trials": complete, "required": len(expected_trials)}))
    if args.stage_resume and complete < len(expected_trials):
        if not (destination / "search_resume.pt").exists():
            raise ValueError("No epoch checkpoint to resume; inspect the failed run first")
        # Reuse the SAME private dataset. Its original source/features stay intact.
        stage = args.staging.resolve()
        files = [*destination.glob("trial_*.pt"), destination / "search_resume.pt"]
        for path in files:
            shutil.copy2(path, stage / path.name)
        atomic_json(
            stage / "limu9_resume_manifest.json",
            {
                "experiment_id": manifest["experiment_id"],
                "files": {path.name: sha256_file(path) for path in files},
            },
        )
        print("Resume payload staged. Publishing still requires authorized Kaggle upload access.")


if __name__ == "__main__":
    main()
