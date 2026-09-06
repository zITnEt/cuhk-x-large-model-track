import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import json
import argparse
from collections import defaultdict
import hashlib

from cuhkx.data import discover_dataset, load_tables
from cuhkx.stage2 import Stage2Backend
from cuhkx.stage2_head import SINGLE_CHOICE_CATEGORIES, FeatureSet, SEQUENCE_PERMUTATION_LABELS
from cuhkx.adaptive_clip_graph import AdaptiveClipGraph, QuestionPredictionState
from cuhkx.clip_graph import MULTI_COMBINATIONS

def build_cache(args):
    print(f"Building semantic cache for {args.features}...")
    backend = Stage2Backend.load(text_only=True, dtype="bf16" if "fp32" not in str(args.features) else "fp32")
    
    features = FeatureSet.load(args.features)
    paths = discover_dataset()
    train_df, test_df, _ = load_tables(paths)
    df = pd.concat([train_df, test_df])
    df = df.set_index('qa_id')
    
    qa_ids = []
    categories = []
    embeddings = []
    
    for i in tqdm(range(len(features.qa_ids))):
        qa_id = features.qa_ids[i]
        cat = features.categories[i]
        row = df.loc[qa_id]
        
        if cat in SINGLE_CHOICE_CATEGORIES:
            mask = features.option_mask[i]
            embs = features.text[i, mask]
            qa_ids.append(qa_id)
            categories.append(cat)
            embeddings.append(embs)
        elif cat == "multi":
            labels, embs = backend.encode_multi_combinations(row)
            qa_ids.append(qa_id)
            categories.append(cat)
            embeddings.append(embs)
        elif cat == "sequence":
            labels, embs = backend.encode_sequence_permutations(row)
            qa_ids.append(qa_id)
            categories.append(cat)
            embeddings.append(embs)
            
    os.makedirs(args.output.parent, exist_ok=True)
    np.savez(args.output,
             qa_ids=np.array(qa_ids),
             categories=np.array(categories),
             candidate_embeddings=np.array(embeddings, dtype=object))
    print(f"Saved semantic cache to {args.output}")

def build_prediction_states(evidence_raw_path, cache_path, df):
    evidence = np.load(evidence_raw_path, allow_pickle=True).item()
    cache = np.load(cache_path, allow_pickle=True)
    cache_embs = {qa: emb for qa, emb in zip(cache['qa_ids'], cache['candidate_embeddings'])}
    
    states = []
    for qa_id, ev in evidence.items():
        if qa_id not in cache_embs: continue
        cat = df.at[qa_id, 'category']
        path = str(df.at[qa_id, 'path']).replace("\\", "/").strip().casefold()
        
        if cat in SINGLE_CHOICE_CATEGORIES:
            probs = ev['parent_probs'][:len(cache_embs[qa_id])]
            if np.sum(probs) > 0: probs = probs / np.sum(probs)
            labels = tuple(['A', 'B', 'C', 'D'][:len(probs)])
        elif cat == "multi":
            opt_logits = ev['parent_opt_logits']
            card_logits = ev['parent_card_logits']
            # Convert set scores to probs.
            # Using set scores directly which were already properly formed.
            # Wait, parent_set_scores are log probabilities.
            z = ev['parent_set_scores']
            z = z - np.max(z)
            probs = np.exp(z) / np.sum(np.exp(z))
            labels = tuple("".join(['A', 'B', 'C', 'D'][j] for j in subset) for subset in MULTI_COMBINATIONS)
        elif cat == "sequence":
            z = ev['parent_perm_scores']
            z = z - np.max(z)
            probs = np.exp(z) / np.sum(np.exp(z))
            labels = tuple(SEQUENCE_PERMUTATION_LABELS)
            
        embs = cache_embs[qa_id]
        # Normalize
        norms = np.linalg.norm(embs, axis=-1, keepdims=True)
        embs = embs / np.clip(norms, 1e-12, None)
        
        state = QuestionPredictionState(
            qa_id=qa_id,
            clip_key=path,
            category=cat,
            candidate_labels=labels,
            probabilities=probs,
            candidate_embeddings=embs
        )
        states.append(state)
    return states

def export_prediction_states(args):
    print("Loading tables...")
    paths = discover_dataset()
    train_df, test_df, _ = load_tables(paths)
    df = pd.concat([train_df, test_df])
    df = df.set_index('qa_id')
    states = build_prediction_states(args.evidence, args.cache, df)
    
    # Save states to a pickle to avoid recalculating
    import pickle
    os.makedirs(args.output.parent, exist_ok=True)
    with open(args.output, 'wb') as f:
        pickle.dump(states, f)
    print(f"Saved {len(states)} prediction states to {args.output}")

def evaluate_predictions(preds, ground_truth):
    correct = 0
    cat_correct = defaultdict(int)
    cat_total = defaultdict(int)
    
    for qa_id, p in preds.items():
        if qa_id not in ground_truth: continue
        gt = ground_truth[qa_id]
        cat = gt['category']
        cat_total[cat] += 1
        if p == gt['answer']:
            correct += 1
            cat_correct[cat] += 1
            
    exact_acc = correct / max(len(preds), 1)
    cat_accs = {cat: cat_correct[cat] / cat_total[cat] for cat in cat_total}
    macro_acc = np.mean(list(cat_accs.values())) if cat_accs else 0.0
    
    return exact_acc, macro_acc, cat_accs

def search_lambda(args):
    import pickle
    with open(args.states, 'rb') as f:
        states = pickle.load(f)
        
    print(f"Loaded {len(states)} states. Fitting null thresholds...")
    graph = AdaptiveClipGraph({})
    thresholds = graph.fit_null_thresholds(states)
    print(f"Fitted thresholds: {thresholds}")
    
    paths = discover_dataset()
    train_df, test_df, _ = load_tables(paths)
    df = pd.concat([train_df, test_df])
    ground_truth = {}
    for qa_id, row in df.set_index('qa_id').iterrows():
        if pd.notna(row.get('answer')):
            ground_truth[qa_id] = {'answer': str(row['answer']), 'category': row['category']}
            
    raw_preds = {}
    for s in states:
        raw_preds[s.qa_id] = str(s.candidate_labels[np.argmax(s.probabilities)])
        
    raw_ex, raw_ma, _ = evaluate_predictions(raw_preds, ground_truth)
    print(f"Raw OOF exact: {raw_ex:.4f}, macro: {raw_ma:.4f}")
    
    lambdas = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
    best_lam = 0.0
    best_ma = raw_ma
    results = []
    
    for lam in lambdas:
        graph = AdaptiveClipGraph({
            'lambda_max': lam,
            'null_thresholds': thresholds,
            'global_null_fallback': graph.global_null_fallback
        })
        preds_idx = graph.rerank(states)
        preds = {s.qa_id: str(s.candidate_labels[preds_idx[s.qa_id]]) for s in states}
        
        ex, ma, cats = evaluate_predictions(preds, ground_truth)
        print(f"Lambda {lam:.1f} -> Exact: {ex:.4f} | Macro: {ma:.4f}")
        results.append({'lambda': lam, 'exact': ex, 'macro': ma})
        
        if ma > best_ma:
            best_ma = ma
            best_lam = lam
            
    print(f"Best lambda: {best_lam} with Macro {best_ma:.4f}")
    
    config = {
        "method": "adaptive_same_clip_graph_v1",
        "lambda_max": best_lam,
        "graph_reliability_min": 0.5,
        "null_quantile": 0.95,
        "graph_z_clip": 2.0,
        "source_reliability": "half_inverse_normalized_entropy_plus_half_top2_margin",
        "target_uncertainty": "one_minus_top2_margin",
        "message_passing": "one_pass_raw_predictions_only",
        "null_thresholds": thresholds,
        "global_null_fallback": graph.global_null_fallback,
        "results": results
    }
    
    os.makedirs(args.output.parent, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Saved config to {args.output}")

def build_submission(args):
    import pickle
    with open(args.states, 'rb') as f:
        states = pickle.load(f)
        
    with open(args.config, 'r') as f:
        config = json.load(f)
        
    graph = AdaptiveClipGraph(config)
    preds_idx, diags, edge_diags = graph.rerank(states, return_diagnostics=True)
    
    sub = []
    for s in states:
        sub.append({'qa_id': s.qa_id, 'prediction': str(s.candidate_labels[preds_idx[s.qa_id]])})
        
    os.makedirs(args.output.parent, exist_ok=True)
    pd.DataFrame(sub).to_csv(args.output, index=False)
    print(f"Saved submission to {args.output}")
    
    pd.DataFrame(list(diags.values())).to_csv(args.output.parent / 'diagnostics.csv', index=False)
    pd.DataFrame(edge_diags).to_csv(args.output.parent / 'edge_diagnostics.csv', index=False)
    print("Saved diagnostics.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    
    p = sub.add_parser("build-cache")
    p.add_argument("--features", required=True)
    p.add_argument("--output", required=True, type=Path)
    
    p = sub.add_parser("export-states")
    p.add_argument("--evidence", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True, type=Path)
    
    p = sub.add_parser("fit-graph")
    p.add_argument("--states", required=True)
    p.add_argument("--output", required=True, type=Path)
    
    p = sub.add_parser("build-submission")
    p.add_argument("--states", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True, type=Path)
    
    args = parser.parse_args()
    if args.command == "build-cache":
        build_cache(args)
    elif args.command == "export-states":
        export_prediction_states(args)
    elif args.command == "fit-graph":
        search_lambda(args)
    elif args.command == "build-submission":
        build_submission(args)
