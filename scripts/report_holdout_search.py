"""Write reviewable statistics for the completed Format31 fixed-holdout search."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "artifacts/models/format31_holdout_20260907"


def rows(record: dict) -> list[dict]:
    stats = record["statistics"]
    base = {"trial": record["trial"]["id"], "worker": record["trial"]["worker"], **record["trial"]["hyperparameters"]}
    output = []
    for split, values in stats.items():
        if not isinstance(values, dict) or "rows" not in values:
            continue
        output.append({**base, "slice": split, "rows": values["rows"], "correct": values["correct"], "accuracy": values["accuracy"], "nll": values["nll"], "brier": values["brier"]})
    return output


def main() -> None:
    manifest = json.loads((ROOT / "manifest.json").read_text())
    manifest_hash = __import__("hashlib").sha256((ROOT / "manifest.json").read_bytes()).hexdigest()
    records = []
    for trial in manifest["trials"]:
        path = ROOT / trial["worker"] / f"trial_{trial['id']:02d}" / "result.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record.get("manifest_sha256") == manifest_hash and record.get("epochs_completed") == manifest["epochs"]:
                records.append(record)
    ranked = sorted(records, key=lambda r: (-r["statistics"]["validation"]["accuracy"], r["statistics"]["validation"]["nll"], r["trial"]["id"]))
    out = ROOT / "statistics"
    out.mkdir(exist_ok=True)
    all_rows = [row for record in records for row in rows(record)]
    for name, data in (("all_slices.csv", all_rows), ("leaderboard.csv", [r for r in all_rows if r["slice"] == "validation"])):
        with (out / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted({key for row in data for key in row}))
            writer.writeheader(); writer.writerows(data)
    best = ranked[0]
    best_rows = rows(best)
    with (out / "best_trial_slices.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in best_rows for key in row}))
        writer.writeheader(); writer.writerows(best_rows)
    validation = [r["statistics"]["validation"]["accuracy"] for r in records]
    summary = {"planned_trials": len(manifest["trials"]), "completed_trials": len(records), "workers": {w: sum(r["trial"]["worker"] == w for r in records) for w in ("kaggle", "laptop")}, "validation_accuracy": {"min": min(validation), "mean": sum(validation)/len(validation), "max": max(validation)}, "best": best}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "report.md").write_text(
        "# Format31 stopped holdout search\n\n"
        f"Completed **{len(records)} of {len(manifest['trials'])}** planned 100-epoch points: "
        f"{summary['workers']['kaggle']} Kaggle and {summary['workers']['laptop']} laptop.\n\n"
        f"Best observed point: trial {best['trial']['id']} ({best['trial']['worker']}), validation exact accuracy "
        f"**{best['statistics']['validation']['accuracy']:.4%}**, NLL **{best['statistics']['validation']['nll']:.4f}**.\n\n"
        "`leaderboard.csv` contains every completed trial and hyperparameter point; `all_slices.csv` contains overall, category, and subject train/validation metrics; `best_trial_slices.csv` isolates the winning trial. The fixed holdout was used for tuning, so its winner score is not an unbiased final performance estimate.\n",
        encoding="utf-8",
    )
    print(json.dumps({"completed": len(records), "best_trial": best["trial"]["id"], "best_accuracy": best["statistics"]["validation"]["accuracy"]}))


if __name__ == "__main__": main()
