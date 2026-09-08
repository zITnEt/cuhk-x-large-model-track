import numpy as np
import pandas as pd
import sys
from pathlib import Path
sys.path.insert(0, str(Path('src').resolve()))
from cuhkx.clip_graph import ClipGraphReranker

def evaluate(df, evidence):
    correct = 0
    total = 0
    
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
        total += 1
        
    return correct / total if total > 0 else 0.0

# Subclass to implement edge dropout
class AblatedClipGraphReranker(ClipGraphReranker):
    def __init__(self, df, evidence, allowed_edges="all"):
        super().__init__(df, evidence)
        self.allowed_edges = allowed_edges
        
    def calculate_support(self, qa_id, opt_idx):
        path = self.df.at[qa_id, 'path']
        cat = self.df.at[qa_id, 'category']
        siblings = [q for q in self.clip_groups[path] if q != qa_id]
        
        from cuhkx.clip_graph import extract_words, jaccard_similarity
        
        support = 0.0
        opt_words = extract_words(self._option_text(qa_id, opt_idx))
        
        for q_sib in siblings:
            sib_cat = self.df.at[q_sib, 'category']
            
            if self.allowed_edges == "same_category" and sib_cat != cat:
                continue
            if self.allowed_edges == "cross_category" and sib_cat == cat:
                continue
                
            sib_ev = self.evidence[q_sib]
            
            if sib_cat in ["single", "emotion", "combination", "object_interaction"]:
                sib_probs = sib_ev['parent_probs']
                for j in range(4):
                    sib_opt_words = extract_words(self._option_text(q_sib, j))
                    sim = jaccard_similarity(opt_words, sib_opt_words)
                    support += sim * sib_probs[j]
            elif sib_cat == "multi":
                opt_probs = 1.0 / (1.0 + np.exp(-sib_ev['parent_calibrated_opt']))
                for j in range(4):
                    sib_opt_words = extract_words(self._option_text(q_sib, j))
                    sim = jaccard_similarity(opt_words, sib_opt_words)
                    support += sim * opt_probs[j]
            elif sib_cat == "sequence":
                for j in range(4):
                    sib_opt_words = extract_words(self._option_text(q_sib, j))
                    sim = jaccard_similarity(opt_words, sib_opt_words)
                    support += sim * 1.0
                    
        return support

def run_experiment():
    print("Loading data...")
    df = pd.read_csv('artifacts/clip_graph/v1_experiment/validation_set.csv', index_col='qa_id')
    evidence_raw = np.load('artifacts/clip_graph/v1_experiment/parent_evidence_raw.npy', allow_pickle=True).item()
    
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
        
    baseline_acc = evaluate(df, baseline_ev)
    print(f"Baseline: {baseline_acc:.4f}")
    
    best_lam = 5.0
    
    print("\n[Test] Standard Reranker (All Edges)")
    reranker = AblatedClipGraphReranker(df, evidence_raw, allowed_edges="all")
    adjusted = reranker.rerank(lam=best_lam)
    acc = evaluate(df, adjusted)
    print(f"Accuracy: {acc:.4f} (+{(acc - baseline_acc)*100:.2f}%)")
    
    print("\n[Negative Control 2a] Same Category Edges Only")
    reranker_same = AblatedClipGraphReranker(df, evidence_raw, allowed_edges="same_category")
    adjusted_same = reranker_same.rerank(lam=best_lam)
    acc_same = evaluate(df, adjusted_same)
    print(f"Accuracy: {acc_same:.4f} (+{(acc_same - baseline_acc)*100:.2f}%)")
    
    print("\n[Negative Control 2b] Cross Category Edges Only")
    reranker_cross = AblatedClipGraphReranker(df, evidence_raw, allowed_edges="cross_category")
    adjusted_cross = reranker_cross.rerank(lam=best_lam)
    acc_cross = evaluate(df, adjusted_cross)
    print(f"Accuracy: {acc_cross:.4f} (+{(acc_cross - baseline_acc)*100:.2f}%)")

if __name__ == "__main__":
    run_experiment()
