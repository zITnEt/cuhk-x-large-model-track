import numpy as np
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path('../cuhkx-clip-graph/src').resolve()))
from cuhkx.clip_graph import ClipGraphReranker

def evaluate(df, evidence):
    correct = 0
    total = 0
    cat_correct = {cat: 0 for cat in df['category'].unique()}
    cat_total = {cat: 0 for cat in df['category'].unique()}
    
    for qa_id, row in df.iterrows():
        if qa_id not in evidence:
            continue
            
        ev = evidence[qa_id]
        cat = row['category']
        gt = str(row['answer']).strip()
        
        pred_idx = ev.get('prediction', 0)
        
        if cat in ["single", "emotion", "combination", "object_interaction"]:
            pred_letter = ['A', 'B', 'C', 'D'][pred_idx]
        elif cat == "multi":
            from cuhkx.clip_graph import MULTI_COMBINATIONS
            subset = MULTI_COMBINATIONS[pred_idx]
            pred_letter = "".join(['A', 'B', 'C', 'D'][i] for i in subset)
        elif cat == "sequence":
            from cuhkx.clip_graph import SEQUENCE_PERMUTATIONS
            perm = SEQUENCE_PERMUTATIONS[pred_idx]
            pred_letter = "".join(['A', 'B', 'C', 'D'][i] for i in perm)
            
        if pred_letter == gt:
            correct += 1
            cat_correct[cat] += 1
        total += 1
        cat_total[cat] += 1
        
    overall = correct / total if total > 0 else 0.0
    cat_acc = {cat: (cat_correct[cat] / cat_total[cat] if cat_total[cat] > 0 else 0.0) for cat in cat_total}
    return overall, cat_acc

def main():
    df = pd.read_csv('../cuhkx-clip-graph/artifacts/clip_graph/v1_experiment/validation_set.csv', index_col='qa_id')
    evidence_raw = np.load('../cuhkx-clip-graph/artifacts/clip_graph/v1_experiment/parent_evidence_raw.npy', allow_pickle=True).item()
    
    reranker = ClipGraphReranker(df, evidence_raw)
    
    # Baseline
    baseline_ev = {}
    for qa_id, ev in evidence_raw.items():
        new_ev = dict(ev)
        cat = df.at[qa_id, 'category']
        if cat in ["single", "emotion", "combination", "object_interaction"]:
            new_ev['prediction'] = np.argmax(ev['parent_logits'])
        elif cat == "multi":
            new_ev['prediction'] = np.argmax(ev['parent_set_scores'])
        elif cat == "sequence":
            new_ev['prediction'] = np.argmax(ev['parent_perm_scores'])
        baseline_ev[qa_id] = new_ev
        
    base_over, base_cat = evaluate(df, baseline_ev)
    
    lam = 10.0
    adjusted = reranker.rerank(lam=lam)
    adj_over, adj_cat = evaluate(df, adjusted)
    
    print("Category-wise validation results (Baseline -> Clip Graph Reranked with lambda=10.0):")
    for cat in base_cat:
        print(f"  {cat}: {base_cat[cat]*100:.2f}% -> {adj_cat[cat]*100:.2f}% (+{(adj_cat[cat] - base_cat[cat])*100:.2f}%)")
    print(f"\nOverall: {base_over*100:.2f}% -> {adj_over*100:.2f}% (+{(adj_over - base_over)*100:.2f}%)")

if __name__ == "__main__":
    main()
