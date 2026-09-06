"""Audit completed CV predictions and produce decision-oriented diagnostic artifacts."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "artifacts/models/hierarchical_cv_20260906"
OUT = ROOT / "diagnostic_report"


def dump_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def flatten(r, fold):
    c = r["category"]
    labels = r["set_labels"] if c == "multi" else (
        r["sequence_labels"] if c == "sequence" else r["option_labels"])
    probs = np.array(r["set_probabilities"] if c == "multi" else (
        r["permutation_probabilities"] if c == "sequence" else r["option_probabilities"]))
    assert np.isfinite(probs).all() and abs(probs.sum() - 1) < 1e-5
    gold = labels.index(r["correct_answer"])
    target = np.zeros(len(probs)); target[gold] = 1
    s = np.sort(probs)
    x = {k: r[k] for k in ("split", "qa_id", "recording_id", "subject", "category",
                            "correct_answer", "predicted_answer")}
    x.update(fold=fold, available_modalities="|".join(r["available_modalities"]),
        correct=int(r["correct_answer"] == r["predicted_answer"]), confidence=float(probs.max()),
        gold_probability=float(probs[gold]), nll=float(-np.log(max(probs[gold], 1e-30))),
        brier=float(np.sum((probs-target)**2)), margin=float(s[-1]-s[-2]),
        entropy=float(-np.sum(probs*np.log(np.maximum(probs, 1e-30)))),
        gold_rank=int(1+np.sum(probs > probs[gold])))
    if c == "multi":
        a,b=set(r["correct_answer"]),set(r["predicted_answer"])
        k=len(a); rank=np.argsort(-np.asarray(r["option_logits"]))[:k]
        x.update(gold_count=k, decoded_count=len(b), count_head=r["predicted_cardinality"],
            count_correct=int(len(b)==k), count_head_correct=int(r["predicted_cardinality"]==k),
            false_positive=len(b-a), false_negative=len(a-b),
            precision=len(a&b)/len(b), recall=len(a&b)/len(a), f1=2*len(a&b)/(len(a)+len(b)),
            jaccard=len(a&b)/len(a|b), hamming=(len(a-b)+len(b-a))/4,
            oracle_count_correct=int(set("ABCD"[i] for i in rank)==a))
    if c == "sequence":
        a,b=r["correct_answer"],r["predicted_answer"]
        inversions=sum(b.index(a[i])>b.index(a[j]) for i in range(4) for j in range(i+1,4))
        win=np.asarray(r["window_action_blank_probabilities"])
        x.update(inversions=inversions, pairwise_accuracy=1-inversions/6,
            position_accuracy=sum(x==y for x,y in zip(a,b))/4,
            blank_probability=float(win[:,-1].mean()),
            blank_argmax_fraction=float((win.argmax(1)==4).mean()))
    return x


def metrics(rows):
    conf=np.array([r["confidence"] for r in rows]); correct=np.array([r["correct"] for r in rows])
    bins=[]
    for i in range(10):
        mask=(conf>=i/10)&((conf<(i+1)/10) if i<9 else (conf<=1))
        if mask.any():
            bins.append({"lower":i/10,"upper":(i+1)/10,"rows":int(mask.sum()),
                "accuracy":float(correct[mask].mean()),"confidence":float(conf[mask].mean())})
    result={"rows":len(rows),"accuracy":float(correct.mean()),
        **{k:float(np.mean([r[k] for r in rows])) for k in ("nll","brier","entropy","margin")},
        "ece_10_bins":sum(b["rows"]*abs(b["accuracy"]-b["confidence"]) for b in bins)/len(rows),
        "confident_wrong_90":int(((conf>=.9)&(correct==0)).sum()),"reliability_bins":bins}
    result["selective_accuracy"]={str(t):{"coverage":float((conf>=t).mean()),
        "accuracy":float(correct[conf>=t].mean()) if (conf>=t).any() else None}
        for t in (.5,.7,.9,.95)}
    return result


def main():
    OUT.mkdir(exist_ok=True)
    summaries=[]; all_trial_rows={}; audit=[]
    for worker in ("laptop","kaggle_results"):
        for path in sorted((ROOT/worker).rglob("cv_summary.json")):
            s=json.loads(path.read_text());trial=s["trial"]["id"]
            files=sorted(path.parent.glob("fold_*/selected.predictions.jsonl"))
            val=[]; train=[]; history_rows=[]
            for f in files:
                fold=int(f.parent.name.split("_")[-1])
                with f.open() as stream:
                    for line in stream:
                        row=flatten(json.loads(line),fold)
                        (val if row["split"]=="validation" else train).append(row)
                h=f.parent/"history.jsonl"
                if h.exists():
                    epochs={r["epochs_trained"]:r for r in map(json.loads,h.read_text().splitlines())}
                    for e,r in sorted(epochs.items()):
                        for category, report in r["validation_report"].items():
                            tr=r["train_eval_report"][category];st=r["training_statistics"][category]
                            history_rows.append({"fold":fold,"epoch":e,"category":category,
                                "validation_accuracy":report["validation_exact_accuracy"],
                                "train_accuracy":tr["validation_exact_accuracy"],
                                "train_loss":st["mean_loss"],"gradient_norm":st["mean_gradient_norm"],
                                "clipped_fraction":st["clipped_fraction"],"epoch_seconds":r["epoch_seconds"]})
            if val:
                assert len(val)==4087 and len({r["qa_id"] for r in val})==4087
                assert abs(np.mean([r["correct"] for r in val])-s["oof_accuracy"])<1e-8
                for fold in range(3):
                    assert not {r["subject"] for r in val if r["fold"]==fold}&{
                        r["subject"] for r in train if r["fold"]==fold}
                all_trial_rows[trial]=val
            audit.append({"worker":worker,"trial":trial,"prediction_folds":len(files),
                "validation_rows":len(val),"training_rows":len(train)})
            summaries.append({"trial":trial,"worker":worker,"cv_accuracy":s["oof_accuracy"],
                "fold_std":s["fold_std"], **s["trial"]["hyperparameters"]})
            if trial==27:
                best_val,best_train,best_history=val,train,history_rows
    summaries.sort(key=lambda x:x["cv_accuracy"],reverse=True)
    dump_csv("trial_ranking.csv",summaries);dump_csv("artifact_audit.csv",audit)
    dump_csv("best_epoch_history.csv",best_history)
    with (ROOT.parents[2]/"data/raw/Training/training_qa.csv").open(encoding="utf-8-sig") as f:
        questions={r["qa_id"]:r for r in csv.DictReader(f)}
    for r in best_val:
        q=questions[r["qa_id"]]
        assert q["answer"] == r["correct_answer"]
        r.update(question=q["question"], **{letter:q[letter] for letter in "ABCD"})
        r["gold_text"]=" | ".join(q[c] for c in r["correct_answer"])
        r["predicted_text"]=" | ".join(q[c] for c in r["predicted_answer"])
    emotion_pairs=defaultdict(int)
    for r in best_val:
        if r["category"]=="emotion":emotion_pairs[(r["gold_text"],r["predicted_text"])]+=1
    dump_csv("emotion_semantic_confusions.csv",[{"gold":a,"predicted":b,"rows":n}
        for (a,b),n in sorted(emotion_pairs.items(),key=lambda x:-x[1])])
    count_pairs=defaultdict(int)
    for r in best_val:
        if r["category"]=="multi":count_pairs[(r["gold_count"],r["decoded_count"])]+=1
    dump_csv("multi_count_confusion.csv",[{"gold_count":a,"predicted_count":b,"rows":n}
        for (a,b),n in sorted(count_pairs.items())])
    hp_effects=[]
    yrank=np.argsort(np.argsort([s["cv_accuracy"] for s in summaries]))
    for hp in ("classification_learning_rate","multi_learning_rate","sequence_learning_rate",
               "weight_decay","dropout","modality_dropout"):
        xrank=np.argsort(np.argsort([s[hp] for s in summaries]))
        hp_effects.append({"hyperparameter":hp,"trials":len(summaries),
            "spearman_correlation_with_accuracy":float(np.corrcoef(xrank,yrank)[0,1]),
            "interpretation":"Exploratory association; correlated changes and worker differences prevent causal attribution."})
    dump_csv("hyperparameter_associations.csv",hp_effects)
    best_by_id={r["qa_id"]:r for r in best_val}; complement=[]
    for trial,rows in all_trial_rows.items():
        if trial==27:continue
        complement.append({"trial":trial,"rows":len(rows),
            "rescues_best_errors":sum(r["correct"] and not best_by_id[r["qa_id"]]["correct"] for r in rows),
            "breaks_best_correct":sum(not r["correct"] and best_by_id[r["qa_id"]]["correct"] for r in rows),
            "answer_disagreement":float(np.mean([r["predicted_answer"]!=best_by_id[r["qa_id"]]["predicted_answer"] for r in rows]))})
    dump_csv("model_error_overlap.csv",complement)
    # Common fields keep the main question ledger easy to filter; category-specific details follow.
    common=list(best_val[0])
    common=[k for k in common if all(k in r for r in best_val)]
    dump_csv("best_validation_questions.csv",[{k:r[k] for k in common} for r in best_val])
    dump_csv("confident_errors.csv",[{k:r[k] for k in common} for r in sorted(
        (r for r in best_val if not r["correct"]),key=lambda r:r["confidence"],reverse=True)])
    groups={"validation":metrics(best_val),"train":metrics(best_train)}
    table=[]
    for dimension in ("category","subject","available_modalities"):
        for value in sorted({r[dimension] for r in best_val}):
            v=[r for r in best_val if r[dimension]==value];t=[r for r in best_train if r[dimension]==value]
            m=metrics(v);tm=metrics(t)
            groups[dimension+"/"+value]=m
            table.append({"dimension":dimension,"value":value,"rows":len(v),
                "validation_accuracy":m["accuracy"],"train_eval_accuracy":tm["accuracy"],
                "gap":tm["accuracy"]-m["accuracy"],"nll":m["nll"],"brier":m["brier"],
                "ece":m["ece_10_bins"],"confident_wrong_90":m["confident_wrong_90"]})
    dump_csv("category_subject_modality_metrics.csv",table)
    special={}
    for category in ("multi","sequence"):
        rows=[r for r in best_val if r["category"]==category]
        dump_csv(category+"_errors.csv",rows)
        keys=("f1","precision","recall","jaccard","hamming","count_correct",
              "count_head_correct","oracle_count_correct") if category=="multi" else (
              "pairwise_accuracy","position_accuracy","inversions","blank_probability",
              "blank_argmax_fraction")
        special[category]={k:float(np.mean([r[k] for r in rows])) for k in keys}
    confusions=[]
    for cat in sorted({r["category"] for r in best_val}):
        pairs=defaultdict(int)
        for r in best_val:
            if r["category"]==cat:pairs[(r["correct_answer"],r["predicted_answer"])]+=1
        for (a,b),n in pairs.items():confusions.append({"category":cat,"gold":a,"predicted":b,"rows":n})
    dump_csv("answer_position_confusions.csv",confusions)
    # Resample subjects, preserving the dependence of questions within a subject.
    subjects=sorted({r["subject"] for r in best_val}); rng=np.random.default_rng(42)
    counts=np.array([[sum(r["correct"] for r in best_val if r["subject"]==s),
                      sum(r["subject"]==s for r in best_val)] for s in subjects])
    draws=counts[rng.integers(0,len(subjects),size=(5000,len(subjects)))].sum(1)
    interval=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist()
    difficulty=defaultdict(list)
    for trial,rows in all_trial_rows.items():
        for r in rows:difficulty[r["qa_id"]].append(r["correct"])
    dump_csv("cross_trial_question_difficulty.csv",[{"qa_id":k,"trials":len(v),
        "fraction_correct":float(np.mean(v))} for k,v in sorted(difficulty.items(),key=lambda x:np.mean(x[1]))])
    results={"groups":groups,"special":special,"subject_bootstrap_95_interval":interval,
        "completed_trials":len(summaries),"trials_with_full_predictions":len(all_trial_rows),
        "limitations":["CV used for hyperparameter and epoch selection; bootstrap interval does not remove selection bias.",
        "Answers A/B/C/D are question-relative; use emotion_semantic_confusions.csv for actual option text.",
        "No attention or fusion-gate traces were saved; availability associations do not measure modality contribution.",
        "Training metrics combine two in-sample predictions per question; validation has one per question.",
        "Oracle cardinality is an error diagnostic using gold labels, not deployable accuracy."]}
    (OUT/"diagnostics.json").write_text(json.dumps(results,indent=2))
    lines=["# Cross-validation diagnostic report", "",f"Completed configurations: {len(summaries)}; "
        f"with full predictions: {len(all_trial_rows)}.","", "## Best configuration 27", "",
        f"OOF accuracy: **{groups['validation']['accuracy']:.2%}** across 4,087 questions.",
        f"Subject bootstrap interval: {interval[0]:.2%}–{interval[1]:.2%} (selection bias remains).", "",
        "| Category | Validation | Train eval | Gap | NLL | ECE | Wrong ≥90% confidence |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for r in table:
        if r["dimension"]=="category":lines.append(f"| {r['value']} | {r['validation_accuracy']:.2%} | "
            f"{r['train_eval_accuracy']:.2%} | {r['gap']:.2%} | {r['nll']:.3f} | {r['ece']:.3f} | {r['confident_wrong_90']} |")
    lines += ["", "## Multi diagnostics", "", *[f"- {k}: {v:.4f}" for k,v in special["multi"].items()],
              "", "## Sequence diagnostics", "", *[f"- {k}: {v:.4f}" for k,v in special["sequence"].items()],
              "", "## Interpretation limits", "", *[f"- {s}" for s in results["limitations"]],
              "", "The CSV files alongside this report provide trial ranking, error ledgers, training curves, "
              "subject/category metrics, confidence-ranked errors, and cross-trial question difficulty."]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({"overall":groups["validation"],"special":special,"categories":[r for r in table if r['dimension']=='category']},indent=2))


if __name__=="__main__":main()
