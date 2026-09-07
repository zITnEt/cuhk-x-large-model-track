"""Compare train and held-out validation metrics from the same CV checkpoints."""
import csv
import json
from pathlib import Path

import numpy as np

from analyze_cv_diagnostics import flatten, metrics

ROOT = Path(__file__).resolve().parents[1] / "artifacts/models/hierarchical_cv_20260906"
OUT = ROOT / "diagnostic_report"


def write_csv(name, rows):
    with (OUT/name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader(); writer.writerows(rows)


def main():
    comparisons = []; curves = []; best = {}
    for worker in ("laptop", "kaggle_results"):
        for summary in sorted((ROOT/worker).rglob("cv_summary.json")):
            trial = json.loads(summary.read_text())["trial"]["id"]
            rows = {"train": [], "validation": []}
            for p in sorted(summary.parent.glob("fold_*/selected.predictions.jsonl")):
                fold = int(p.parent.name.split("_")[-1])
                for line in p.open():
                    r = json.loads(line); rows[r["split"]].append(flatten(r, fold))
                hp = p.parent/"history.jsonl"
                for h in map(json.loads, hp.read_text().splitlines()):
                    for c, v in h["validation_report"].items():
                        t = h["train_eval_report"][c]; st = h["training_statistics"][c]
                        curves.append({"worker": worker,"trial": trial,"fold": fold,
                            "epoch": h["epochs_trained"],"category": c,
                            "train_accuracy": t["validation_exact_accuracy"],
                            "validation_accuracy": v["validation_exact_accuracy"],
                            "gap": t["validation_exact_accuracy"]-v["validation_exact_accuracy"],
                            "training_loss": st["mean_loss"],"gradient_norm": st["mean_gradient_norm"],
                            "clipped_fraction": st["clipped_fraction"]})
            assert len(rows["validation"]) == 4087 and len(rows["train"]) == 8174
            for category in ["overall"]+sorted({r["category"] for r in rows["validation"]}):
                entry = {"worker": worker,"trial": trial,"category": category}
                pair = {}
                for split in rows:
                    selected = [r for r in rows[split] if category == "overall" or r["category"] == category]
                    m = metrics(selected)
                    for k in ("rows", "accuracy", "nll", "brier", "ece_10_bins", "confident_wrong_90"):
                        entry[split+"_"+k] = m[k]
                    if category in ("multi", "sequence"):
                        keys = ("f1","precision","recall","jaccard","hamming","count_correct",
                                "count_head_correct","oracle_count_correct") if category == "multi" else (
                                "pairwise_accuracy","position_accuracy","inversions","blank_probability",
                                "blank_argmax_fraction")
                        for k in keys: m[k] = float(np.mean([r[k] for r in selected]))
                    pair[split] = m
                entry["accuracy_gap"] = entry["train_accuracy"]-entry["validation_accuracy"]
                comparisons.append(entry)
                if trial == 27: best[category] = pair
    write_csv("all_trials_train_validation.csv", comparisons)
    write_csv("all_trials_epoch_curves.csv", curves)
    (OUT/"best_train_validation_detailed.json").write_text(json.dumps(best, indent=2))
    lines = ["# Training versus held-out validation", "",
        "Same selected configuration-27 checkpoints. Both splits use evaluation mode with dropout disabled.",
        "Training has 8,174 predictions (each question in two training folds); validation has 4,087 predictions "
        "(each question held out once). This report excludes the final all-data model.", "",
        "| Category | Train | Validation | Gap (points) | Train NLL | Val NLL | Train ECE | Val ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c,p in best.items():
        t,v = p['train'],p['validation']
        lines.append(f"| {c} | {t['accuracy']:.2%} | {v['accuracy']:.2%} | "
            f"{100*(t['accuracy']-v['accuracy']):.2f} | {t['nll']:.4f} | {v['nll']:.4f} | "
            f"{t['ece_10_bins']:.4f} | {v['ece_10_bins']:.4f} |")
    for category,keys in (("multi",("f1","precision","recall","jaccard","hamming","count_correct",
                                   "count_head_correct","oracle_count_correct")),
                          ("sequence",("pairwise_accuracy","position_accuracy","inversions","blank_probability",
                                      "blank_argmax_fraction"))):
        lines += ["", "## "+category, "", "| Metric | Train | Validation |", "|---|---:|---:|"]
        for k in keys:lines.append(f"| {k} | {best[category]['train'][k]:.4f} | {best[category]['validation'][k]:.4f} |")
    lines += ["", "All 16 completed configurations: `all_trials_train_validation.csv`.",
        "All category/fold/epoch learning curves: `all_trials_epoch_curves.csv`.",
        "Full best-model distributions, reliability bins and selective-accuracy metrics: `best_train_validation_detailed.json`.",
        "", "These validation scores were used for model and epoch selection; they are not independent test estimates."]
    (OUT/"train_validation_report.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(best,indent=2))


if __name__ == "__main__":main()
