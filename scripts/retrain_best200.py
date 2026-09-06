"""Run the selected configuration and generate the final statistics report."""
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "artifacts/models/hierarchical_best27_200e"


def report():
    trial = ROOT / "laptop/trial_27"
    summary = json.loads((trial / "cv_summary.json").read_text())
    groups = {}
    fold_details = []
    for fold in sorted(trial.glob("fold_*")):
        stats = json.loads((fold / "statistics.json").read_text())
        history = [json.loads(s) for s in (fold / "history.jsonl").read_text().splitlines()]
        fold_details.append({"fold": fold.name, "best_epoch": history[-1]["best_epoch"],
            "epochs": history[-1]["epochs_trained"],
            "training_seconds": sum(h["epoch_seconds"] for h in history),
            "peak_gpu_bytes": max(h["cuda_peak_allocated_bytes"] or 0 for h in history),
            "last_epoch": history[-1]})
        for key, value in stats.items():
            g = groups.setdefault(key, {"rows": 0, "correct": 0, "nll_sum": 0.,
                                        "brier_sum": 0., "confusion": {}})
            for field in ("rows", "correct", "nll_sum", "brier_sum"):
                g[field] += value[field]
            for pair, count in value["confusion"].items():
                g["confusion"][pair] = g["confusion"].get(pair, 0) + count
    for g in groups.values():
        g.update(accuracy=g["correct"] / g["rows"], nll=g["nll_sum"] / g["rows"],
                 brier=g["brier_sum"] / g["rows"])
    result = {"cv_summary": summary, "groups": groups, "fold_details": fold_details,
        "note": "Validation is OOF; training questions occur in two folds. Selected checkpoints "
                "use best validation epoch within 200 epochs. Scores are for hyperparameter tuning."}
    (ROOT / "all_statistics.json").write_text(json.dumps(result, indent=2))
    lines = ["# 200-epoch retraining results", "",
        f"OOF exact accuracy: **{summary['oof_accuracy']:.2%}**", "",
        "| Split/category | Rows | Accuracy | NLL | Brier |",
        "|---|---:|---:|---:|---:|"]
    for key, g in groups.items():
        if "/subject/" not in key:
            lines.append(f"| {key} | {g['rows']} | {g['accuracy']:.2%} | "
                         f"{g['nll']:.4f} | {g['brier']:.4f} |")
    lines += ["", result["note"], "", "Full statistics: `all_statistics.json`.",
              "Per-question predictions and epoch histories are in each `laptop/trial_27/fold_*`."]
    (ROOT / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    env = dict(os.environ, PYTHONPATH=str(
        PROJECT / "artifacts/models/hierarchical_cv_20260906/runtime"))
    subprocess.run([sys.executable, "-u", "-m", "cuhkx.hierarchical_cv_search", "run",
        "--features", str(PROJECT / "artifacts/features/stage2_train_hierarchical_aux12_v2.npz"),
        "--manifest", str(ROOT / "manifest.json"), "--output", str(ROOT / "laptop"),
        "--worker", "laptop"], cwd=PROJECT, env=env, check=True,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        stdout=sys.stdout, stderr=sys.stderr)
    report()
