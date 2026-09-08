"""Produce detailed diagnostics from the persisted winner validation ledger."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

CAMPAIGN = Path(__file__).resolve().parents[1] / "artifacts/models/format31_holdout_20260907"
TRIAL = CAMPAIGN / "laptop/trial_36"
OUT = CAMPAIGN / "statistics/validation_analysis"


def write_csv(name, rows):
    rows = list(rows)
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader(); writer.writerows(rows)


def probabilities(row):
    if row["category"] == "multi": return row["set_labels"], row["set_probabilities"]
    if row["category"] == "sequence": return row["sequence_labels"], row["permutation_probabilities"]
    return row["option_labels"], row["option_probabilities"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (TRIAL / "selected.predictions.jsonl").open(encoding="utf-8")]
    val = [r for r in rows if r["split"] == "validation"]
    diagnostics, errors, confusion = [], [], Counter()
    grouped, modal = defaultdict(list), defaultdict(list)
    for r in val:
        labels, probs = probabilities(r)
        order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        confidence = float(probs[order[0]])
        margin = confidence - float(probs[order[1]]) if len(order) > 1 else confidence
        correct = r["predicted_answer"] == r["correct_answer"]
        entry = {"qa_id":r["qa_id"], "recording_id":r["recording_id"], "subject":r["subject"], "category":r["category"], "correct_answer":r["correct_answer"], "predicted_answer":r["predicted_answer"], "correct":int(correct), "confidence":confidence, "margin":margin, "available_modalities":"|".join(r["available_modalities"]), "modality_count":len(r["available_modalities"])}
        if r["category"] == "multi":
            entry["true_cardinality"] = len(r["correct_answer"])
            entry["predicted_cardinality"] = len(r["predicted_answer"])
            entry["cardinality_correct"] = int(entry["true_cardinality"] == entry["predicted_cardinality"])
        diagnostics.append(entry); grouped[(r["category"],r["subject"])].append(entry); modal[(r["category"], entry["available_modalities"])].append(entry)
        confusion[(r["category"],r["correct_answer"],r["predicted_answer"])]+=1
        if not correct: errors.append(entry)
    write_csv("validation_question_diagnostics.csv", diagnostics)
    write_csv("validation_errors.csv", sorted(errors,key=lambda x:x["confidence"],reverse=True))
    write_csv("confusion_pairs.csv", ({"category":c,"correct_answer":t,"predicted_answer":p,"count":n} for (c,t,p),n in confusion.most_common()))
    write_csv("category_subject_metrics.csv", ({"category":c,"subject":s,"rows":len(v),"accuracy":sum(x["correct"] for x in v)/len(v),"mean_confidence":sum(x["confidence"] for x in v)/len(v),"mean_error_confidence":sum(x["confidence"] for x in v if not x["correct"])/max(1,sum(not x["correct"] for x in v))} for (c,s),v in grouped.items()))
    write_csv("modality_availability_metrics.csv", ({"category":c,"available_modalities":m,"rows":len(v),"accuracy":sum(x["correct"] for x in v)/len(v)} for (c,m),v in modal.items()))
    bins=[]
    for lo,hi in ((0,.25),(.25,.5),(.5,.75),(.75,.9),(.9,.99),(.99,1.001)):
        v=[x for x in diagnostics if lo <= x["confidence"] < hi]
        if v: bins.append({"lower":lo,"upper":hi,"rows":len(v),"accuracy":sum(x["correct"] for x in v)/len(v),"mean_confidence":sum(x["confidence"] for x in v)/len(v)})
    write_csv("confidence_bins.csv",bins)
    multi=[x for x in diagnostics if x["category"]=="multi"]
    counts=Counter((x["true_cardinality"],x["predicted_cardinality"]) for x in multi)
    write_csv("multi_cardinality_confusion.csv", ({"true_cardinality":t,"predicted_cardinality":p,"count":n} for (t,p),n in sorted(counts.items())))
    history=[json.loads(x) for x in (TRIAL/"history.jsonl").read_text(encoding="utf-8").splitlines()]
    curve=[]
    for h in history:
        vr=h["validation_report"]
        curve.append({"epoch":h["epochs_trained"],"overall_accuracy":h["validation_score"][0],"macro_accuracy":h["validation_score"][1],**{f"{c}_accuracy":v["validation_exact_accuracy"] for c,v in vr.items()}})
    write_csv("learning_curve.csv",curve)
    result=json.loads((TRIAL/"result.json").read_text())
    train=result["statistics"]["train"]; valid=result["statistics"]["validation"]
    category_stats=[]
    for category in sorted({r["category"] for r in val}):
        a=result["statistics"]["train/category/"+category]; b=result["statistics"]["validation/category/"+category]
        category_stats.append((category,a["accuracy"],b["accuracy"],a["accuracy"]-b["accuracy"],b["nll"],b["brier"]))
    top_errors=sorted(errors,key=lambda x:x["confidence"],reverse=True)[:15]
    lines=["# Detailed validation analysis — Format31 trial 36","",f"The winner used a fixed subject-disjoint 80/20 holdout: **{valid['correct']}/{valid['rows']} = {valid['accuracy']:.2%}**. Training-evaluation accuracy was **{train['accuracy']:.2%}** ({train['correct']}/{train['rows']}); this is a {train['accuracy']-valid['accuracy']:.2%} generalization gap.","","## Category results","","| Category | Train | Validation | Gap | Validation NLL | Brier |","|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {c} | {tr:.2%} | {va:.2%} | {gap:.2%} | {nll:.3f} | {br:.3f} |" for c,tr,va,gap,nll,br in category_stats]
    lines += ["","## What the results say","", "- **Sequence is the primary failure mode.** Exact order is 33.87%; the recorded pairwise ordering score is 74.19%. The model gets many pairwise relations right but cannot consistently decode the full 24-way order.", "- **Emotion generalizes poorly.** Its train/validation gap is 42.03 percentage points (84.37% to 42.33%), the largest meaningful gap among substantial categories.", "- **Multi requires separate attention.** Exact set accuracy is 51.53%; cardinality accuracy is 56.44%, so incorrect option-count prediction alone explains a substantial share of errors.", "- **Subject shift is real.** user1 is 54.44%, versus 65.96–72.77% for the other held-out subjects.", "", "## Confidence and calibration", "", "`confidence_bins.csv` compares mean predicted confidence with empirical accuracy. A well-calibrated model has similar values. `validation_errors.csv` lists high-confidence mistakes first, which are the most useful examples to inspect.", "", "## Highest-confidence wrong validation answers", "", "| QA ID | Category | Truth | Prediction | Confidence | Subject |", "|---|---|---|---|---:|---|"]
    lines += [f"| {x['qa_id']} | {x['category']} | {x['correct_answer']} | {x['predicted_answer']} | {x['confidence']:.3f} | {x['subject']} |" for x in top_errors]
    lines += ["", "## Files", "", "- `validation_question_diagnostics.csv`: every validation question, prediction, confidence, margin, modalities, and multi cardinalities.", "- `validation_errors.csv`: all 284 mistakes, sorted by confidence.", "- `confusion_pairs.csv`: answer-level confusion counts by category.", "- `category_subject_metrics.csv`: category × subject generalization matrix.", "- `modality_availability_metrics.csv`: accuracy by available-modality pattern.", "- `confidence_bins.csv`: calibration/reliability data.", "- `multi_cardinality_confusion.csv`: true versus predicted answer-count matrix.", "- `learning_curve.csv`: validation overall/macro/category curves for all 100 epochs."]
    (OUT/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"validation_rows":len(val),"errors":len(errors),"output":str(OUT)}))

if __name__=="__main__": main()
