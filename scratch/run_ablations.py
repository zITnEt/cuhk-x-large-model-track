import os
import pickle
import numpy as np
import pandas as pd
import json
from cuhkx.data import discover_dataset, load_tables
from cuhkx.adaptive_clip_graph import AdaptiveClipGraph
from cuhkx.adaptive_clip_graph_experiment import evaluate_predictions
import random

def run_ablations():
    print("Loading OOF states...")
    with open('artifacts/clip_graph/v2_vjepa_oof/states.pkl', 'rb') as f:
        states = pickle.load(f)
        
    print("Loading ground truth...")
    paths = discover_dataset()
    train_df, test_df, _ = load_tables(paths)
    df = pd.concat([train_df, test_df])
    ground_truth = {}
    for qa_id, row in df.set_index('qa_id').iterrows():
        if pd.notna(row.get('answer')):
            ground_truth[qa_id] = {'answer': str(row['answer']), 'category': row['category']}
            
    print("Loading config...")
    with open('artifacts/clip_graph/v2_vjepa_oof/config.json', 'r') as f:
        config = json.load(f)
        
    print("\n--- A. Raw Neural Model ---")
    raw_preds = {s.qa_id: str(s.candidate_labels[np.argmax(s.probabilities)]) for s in states}
    raw_ex, raw_ma, _ = evaluate_predictions(raw_preds, ground_truth)
    print(f"Raw Exact: {raw_ex:.4f} | Raw Macro: {raw_ma:.4f}")
    
    print("\n--- B. Legacy Graph ---")
    from cuhkx.clip_graph import ClipGraphReranker
    evidence_raw = np.load('artifacts/clip_graph/v2_vjepa_oof/parent_evidence_raw.npy', allow_pickle=True).item()
    legacy = ClipGraphReranker(df.set_index('qa_id'), evidence_raw)
    legacy_ev = legacy.rerank(lam=10.0)
    legacy_preds = {}
    for qa_id, ev in legacy_ev.items():
        cat = df.set_index('qa_id').at[qa_id, 'category']
        pred_idx = ev.get('prediction', 0)
        
        if cat in ["single", "emotion", "combination", "object_interaction"]:
            pred_letter = ['A', 'B', 'C', 'D'][pred_idx]
        elif cat == "multi":
            from cuhkx.clip_graph import MULTI_COMBINATIONS
            subset = MULTI_COMBINATIONS[pred_idx]
            pred_letter = "".join(['A', 'B', 'C', 'D'][i] for i in subset)
        elif cat == "sequence":
            from cuhkx.stage2_head import SEQUENCE_PERMUTATION_LABELS
            pred_letter = SEQUENCE_PERMUTATION_LABELS[pred_idx]
        legacy_preds[qa_id] = pred_letter
    leg_ex, leg_ma, _ = evaluate_predictions(legacy_preds, ground_truth)
    print(f"Legacy Exact: {leg_ex:.4f} | Legacy Macro: {leg_ma:.4f}")
    
    print("\n--- C. Adaptive Graph ---")
    graph = AdaptiveClipGraph(config)
    preds_idx, diags, _ = graph.rerank(states, return_diagnostics=True)
    preds = {s.qa_id: str(s.candidate_labels[preds_idx[s.qa_id]]) for s in states}
    ex, ma, _ = evaluate_predictions(preds, ground_truth)
    print(f"Adaptive Exact: {ex:.4f} | Adaptive Macro: {ma:.4f}")
    
    rescues = 0
    damages = 0
    for qa_id, d in diags.items():
        if d['intervened']:
            raw = raw_preds[qa_id]
            final = preds[qa_id]
            gt = ground_truth[qa_id]['answer']
            if raw != gt and final == gt: rescues += 1
            if raw == gt and final != gt: damages += 1
    total_intervened = sum(1 for d in diags.values() if d['intervened'])
    print(f"Interventions: {total_intervened} | Rescues: {rescues} | Damages: {damages}")
    if total_intervened > 0:
        print(f"Intervention Precision: {rescues / total_intervened:.4f}")
        
    print("\n--- D. Adaptive Graph (No Source Reliability a_j = 1) ---")
    class NoSourceRelGraph(AdaptiveClipGraph):
        def _reliability(self, p, eps=1e-8): return 1.0
    g2 = NoSourceRelGraph(config)
    p_idx2 = g2.rerank(states)
    preds2 = {s.qa_id: str(s.candidate_labels[p_idx2[s.qa_id]]) for s in states}
    ex2, ma2, _ = evaluate_predictions(preds2, ground_truth)
    print(f"No a_j Exact: {ex2:.4f} | Macro: {ma2:.4f}")
    
    print("\n--- E. Adaptive Graph (No Target Uncertainty u_i = 1) ---")
    class NoTargetUncGraph(AdaptiveClipGraph):
        def _target_uncertainty(self, p): return 1.0
    g3 = NoTargetUncGraph(config)
    p_idx3 = g3.rerank(states)
    preds3 = {s.qa_id: str(s.candidate_labels[p_idx3[s.qa_id]]) for s in states}
    ex3, ma3, _ = evaluate_predictions(preds3, ground_truth)
    print(f"No u_i Exact: {ex3:.4f} | Macro: {ma3:.4f}")
    
    print("\n--- F. Shuffled Clip Graph ---")
    import copy
    shuffled_states = copy.deepcopy(states)
    # Shuffle clip keys randomly among the states to simulate random neighborhoods
    clips = [s.clip_key for s in shuffled_states]
    random.Random(42).shuffle(clips)
    for i, s in enumerate(shuffled_states):
        s.clip_key = clips[i]
        
    g4 = AdaptiveClipGraph(config)
    p_idx4 = g4.rerank(shuffled_states)
    preds4 = {s.qa_id: str(s.candidate_labels[p_idx4[s.qa_id]]) for s in states}
    ex4, ma4, _ = evaluate_predictions(preds4, ground_truth)
    print(f"Shuffled Exact: {ex4:.4f} | Macro: {ma4:.4f}")
    
    print("\n--- G. One-pass invariance test ---")
    reversed_states = list(reversed(states))
    p_idx5 = graph.rerank(reversed_states)
    # Check if predictions are identical
    identical = True
    for qa_id in p_idx5:
        if p_idx5[qa_id] != preds_idx[qa_id]:
            identical = False
            break
    print(f"Reversed order identical to original: {identical}")

if __name__ == '__main__':
    run_ablations()
