"""Detailed audit of the final all-data model's training history and predictions."""
import csv
import html
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze_cv_diagnostics import flatten, metrics

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/models/hierarchical_all_data_200e"
OUT = RUN / "diagnostic_report"


def csv_out(name, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    history = [json.loads(s) for s in (RUN / "history.jsonl").read_text().splitlines()]
    assert [h["epoch"] for h in history] == list(range(1, 201))
    with (ROOT / "data/raw/Training/training_qa.csv").open(encoding="utf-8-sig") as f:
        questions = {r["qa_id"]: r for r in csv.DictReader(f)}
    records = []
    raw_records = []
    for line in (RUN / "final_200e.predictions.jsonl").open():
        raw = json.loads(line); raw_records.append(raw)
        assert raw["split"] == "train"
        r = flatten(raw, 0); q = questions[r["qa_id"]]
        assert q["answer"] == r["correct_answer"]
        r.update(question=q["question"], **{c: q[c] for c in "ABCD"})
        r["gold_text"] = " | ".join(q[c] for c in r["correct_answer"])
        r["predicted_text"] = " | ".join(q[c] for c in r["predicted_answer"])
        records.append(r)
    assert len(records) == len({r["qa_id"] for r in records}) == 4087
    overall = metrics(records)
    errors = sorted([r for r in records if not r["correct"]], key=lambda r: -r["confidence"])
    csv_out("all_questions.csv", records)
    csv_out("remaining_errors.csv", errors)
    categories = sorted({r["category"] for r in records})
    grouped = {}; table = []
    for dimension in ("category", "subject", "recording_id", "available_modalities"):
        for value in sorted({r[dimension] for r in records}):
            rows = [r for r in records if r[dimension] == value]
            m = metrics(rows)
            grouped[dimension + "/" + value] = m
            table.append({"dimension": dimension, "value": value, "rows": len(rows),
                "correct": sum(r["correct"] for r in rows),
                "errors": sum(not r["correct"] for r in rows),
                **{k: m[k] for k in ("accuracy", "nll", "brier", "entropy", "ece_10_bins", "confident_wrong_90")},
                "top2_accuracy": float(np.mean([r["gold_rank"] <= 2 for r in rows])),
                "mean_confidence": float(np.mean([r["confidence"] for r in rows]))})
    for dim in ("category", "subject", "recording_id", "available_modalities"):
        csv_out(dim + "_metrics.csv", [r for r in table if r["dimension"] == dim])
    csv_out("reliability_bins.csv", overall["reliability_bins"])
    confusion = Counter((r["category"], r["gold_text"], r["predicted_text"]) for r in records)
    csv_out("semantic_confusion.csv", [{"category": c, "gold": a, "predicted": b, "rows": n}
        for (c, a, b), n in sorted(confusion.items(), key=lambda item: -item[1])])
    curves = []; convergence = []
    for c in categories:
        acc = np.array([h["train_eval_report"][c]["train_exact_accuracy"] for h in history])
        cat_rows = [r for r in records if r["category"] == c]
        assert abs(acc[-1] - np.mean([r["correct"] for r in cat_rows])) < 1e-6
        for h in history:
            s = h["training_statistics"][c]
            curves.append({"epoch": h["epoch"], "category": c,
                "eval_accuracy": h["train_eval_report"][c]["train_exact_accuracy"],
                "training_loss_with_dropout": s["mean_loss"],
                "mean_gradient_norm_before_clipping": s["mean_gradient_norm"],
                "clipped_fraction": s["clipped_fraction"], "batches": s["batches"],
                "seconds": s["seconds"]})
        counts = [h["training_statistics"][c] for h in history]
        convergence.append({"category": c, "epoch1_accuracy": float(acc[0]),
            "epoch50_accuracy": float(acc[49]), "epoch100_accuracy": float(acc[99]),
            "epoch150_accuracy": float(acc[149]), "epoch200_accuracy": float(acc[-1]),
            "highest_train_accuracy": float(acc.max()), "highest_train_accuracy_epoch": int(acc.argmax()+1),
            **{f"first_epoch_ge_{int(t*100)}": int(np.flatnonzero(acc >= t)[0]+1) if (acc >= t).any() else None
               for t in (.9, .95, .99)},
            "mean_accuracy_last20": float(acc[-20:].mean()),
            "min_accuracy_last20": float(acc[-20:].min()),
            "max_accuracy_last20": float(acc[-20:].max()),
            "accuracy_change_epoch150_to200": float(acc[-1]-acc[149]),
            "initial_training_loss": counts[0]["mean_loss"], "final_training_loss": counts[-1]["mean_loss"],
            "all_epochs_clip_fraction": sum(s["clipped_batches"] for s in counts)/sum(s["batches"] for s in counts),
            "final_mean_gradient_norm": counts[-1]["mean_gradient_norm"],
            "training_seconds": sum(s["seconds"] for s in counts)})
    csv_out("learning_curves.csv", curves); csv_out("convergence.csv", convergence)
    runtime = {"epochs": 200, "epoch_seconds_sum": sum(h["epoch_seconds"] for h in history),
        "mean_epoch_seconds": float(np.mean([h["epoch_seconds"] for h in history])),
        "median_epoch_seconds": float(np.median([h["epoch_seconds"] for h in history])),
        "min_epoch_seconds": min(h["epoch_seconds"] for h in history),
        "max_epoch_seconds": max(h["epoch_seconds"] for h in history),
        "peak_allocated_gpu_GiB": max(h["cuda_peak_allocated_bytes"] for h in history)/2**30,
        "optimizer_steps": sum(s["batches"] for h in history for s in h["training_statistics"].values()),
        "question_presentations": 200*4087, "learning_rates": history[-1]["learning_rates"]}
    multi = [r for r in records if r["category"] == "multi"]
    special = {"multi": {k: float(np.mean([r[k] for r in multi])) for k in (
        "precision", "recall", "f1", "jaccard", "hamming", "count_correct", "count_head_correct", "oracle_count_correct")}}
    special["multi"].update(count_mean_absolute_error=float(np.mean([abs(r["gold_count"]-r["decoded_count"]) for r in multi])),
        overcounts=sum(r["decoded_count"] > r["gold_count"] for r in multi),
        undercounts=sum(r["decoded_count"] < r["gold_count"] for r in multi),
        total_false_positive_options=sum(r["false_positive"] for r in multi),
        total_false_negative_options=sum(r["false_negative"] for r in multi))
    seq = [r for r in records if r["category"] == "sequence"]
    special["sequence"] = {k: float(np.mean([r[k] for r in seq])) for k in (
        "pairwise_accuracy", "position_accuracy", "inversions", "blank_probability", "blank_argmax_fraction")}
    special["sequence"]["inversion_histogram"] = dict(Counter(r["inversions"] for r in seq))
    count_conf = Counter((r["gold_count"], r["decoded_count"]) for r in multi)
    csv_out("multi_count_confusion.csv", [{"gold": a, "predicted": b, "rows": n} for (a,b),n in sorted(count_conf.items())])
    csv_out("multi_questions.csv", multi); csv_out("sequence_questions.csv", seq)
    by_count = []
    for k in sorted({r["gold_count"] for r in multi}):
        rows = [r for r in multi if r["gold_count"] == k]
        by_count.append({"gold_count": k, "rows": len(rows),
            "exact_accuracy": float(np.mean([r["correct"] for r in rows])),
            "count_accuracy": float(np.mean([r["count_correct"] for r in rows]))})
    csv_out("multi_by_gold_count.csv", by_count)
    result = {"dataset": {"questions": len(records), "subjects": len({r['subject'] for r in records}),
        "recordings": len({r['recording_id'] for r in records}), "correct": sum(r['correct'] for r in records),
        "errors": len(errors)}, "overall": overall, "groups": grouped,
        "category_table": [r for r in table if r["dimension"] == "category"],
        "special": special, "convergence": convergence, "runtime": runtime,
        "hyperparameters": json.loads((RUN/"manifest.json").read_text())["hyperparameters"],
        "limitations": ["All metrics are in-sample training results; no held-out questions.",
            "Epoch losses use dropout and modality dropout; final probabilities use evaluation mode.",
            "CTC training loss and the normalized 24-order NLL are different objectives.",
            "Final predictions were saved only at epoch 200; per-epoch question-level predictions are unavailable.",
            "Attention/fusion traces, per-parameter gradients, and ground-truth temporal alignments were not recorded.",
            "Modality availability groups are observational and are not modality ablations."]}
    (OUT/"all_statistics.json").write_text(json.dumps(result, indent=2))
    lines = ["# Final 200-epoch training diagnostics", "",
        "**These are training-set statistics, measured in evaluation mode. They do not measure generalization.**", "",
        f"{result['dataset']['correct']}/4087 correct; {len(errors)} errors; accuracy {overall['accuracy']:.4%}.", "",
        "| Category | Questions | Errors | Exact accuracy | NLL | Brier | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in result["category_table"]:
        lines.append(f"| {r['value']} | {r['rows']} | {r['errors']} | {r['accuracy']:.2%} | "
                     f"{r['nll']:.5f} | {r['brier']:.5f} | {r['ece_10_bins']:.5f} |")
    lines += ["", "## Multi diagnostics", "", *[f"- {k}: {v}" for k,v in special['multi'].items()],
        "", "## Sequence diagnostics", "", *[f"- {k}: {v}" for k,v in special['sequence'].items()],
        "", "## Runtime", "", *[f"- {k}: {v}" for k,v in runtime.items()],
        "", "## Learning progression", "", "| Category | Epoch 1 | Epoch 50 | Epoch 100 | Epoch 150 | Epoch 200 |",
        "|---|---:|---:|---:|---:|---:|"]
    for r in convergence:
        lines.append("| "+r['category']+" | "+" | ".join(f"{r[f'epoch{e}_accuracy']:.2%}" for e in (1,50,100,150,200))+" |")
    lines += ["", "## Limitations", "", *["- "+s for s in result['limitations']],
        "", "## Files", "", *[f"- [{p.name}]({p.name})" for p in sorted(OUT.glob('*.csv'))]]
    (OUT/"report.md").write_text("\n".join(lines), encoding="utf-8")
    # A self-contained browser view uses sortable-looking plain tables with all values available offline.
    sections=[]
    for title, rows in (("Category metrics",result['category_table']), ("Convergence",convergence),
                        ("Remaining errors",errors), ("Subject metrics",[r for r in table if r['dimension']=='subject'])):
        keys=list(dict.fromkeys(k for r in rows for k in r))
        sections.append('<h2>'+title+'</h2><div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(k,'')))+'</td>' for k in keys)+'</tr>' for r in rows)+'</tbody></table></div>')
    (OUT/"report.html").write_text('<!doctype html><meta charset="utf-8"><title>Training diagnostics</title><style>body{font:15px system-ui;margin:32px;color:#172334}table{border-collapse:collapse}td,th{padding:9px;border:1px solid #ddd;text-align:left}th{background:#eef3fa}.scroll{overflow:auto}h2{margin-top:36px}</style><h1>200-epoch training diagnostics</h1><p>Training only: 4,034 / 4,087 correct (98.70%). No held-out validation in this run.</p>'+''.join(sections), encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('dataset','overall','special','runtime','convergence')},indent=2))


if __name__ == "__main__":
    main()
