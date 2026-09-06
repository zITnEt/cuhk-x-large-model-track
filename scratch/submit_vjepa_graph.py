import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path('../cuhkx-clip-graph/src').resolve()))
sys.path.insert(0, str(Path('src').resolve()))
from cuhkx.clip_graph import ClipGraphReranker, MULTI_COMBINATIONS, extract_words, jaccard_similarity
from cuhkx.stage2_head import SEQUENCE_PERMUTATION_LABELS

def generate_submission():
    df = pd.read_csv('artifacts/clip_graph/v2_vjepa_test/test_set.csv', index_col='qa_id')
    evidence_raw = np.load('artifacts/clip_graph/v2_vjepa_test/parent_evidence_raw.npy', allow_pickle=True).item()
    
    print("Running ClipGraphReranker on test set with lambda=10.0...")
    reranker = ClipGraphReranker(df, evidence_raw)
    adjusted_evidence = reranker.rerank(lam=10.0)
    
    print("Generating submission.csv...")
    submission = []
    for qa_id in df.index:
        ev = adjusted_evidence[qa_id]
        cat = df.at[qa_id, 'category']
        pred_idx = ev.get('prediction', 0)
        
        if cat in ["single", "emotion", "combination", "object_interaction"]:
            pred_letter = ['A', 'B', 'C', 'D'][pred_idx]
        elif cat == "multi":
            subset = MULTI_COMBINATIONS[pred_idx]
            pred_letter = "".join(['A', 'B', 'C', 'D'][i] for i in subset)
        elif cat == "sequence":
            pred_letter = SEQUENCE_PERMUTATION_LABELS[pred_idx]
            
        submission.append({'qa_id': qa_id, 'prediction': pred_letter})
        
    sub_df = pd.DataFrame(submission)
    sub_df.to_csv('artifacts/clip_graph/v2_vjepa_test/submission.csv', index=False)
    print("Saved artifacts/clip_graph/v2_vjepa_test/submission.csv")
    
if __name__ == "__main__":
    generate_submission()
