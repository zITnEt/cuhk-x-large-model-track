import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from cuhkx.data import discover_dataset, load_tables
from cuhkx.stage2_head import SharedCategoryMISTHead, FeatureSet, SINGLE_CHOICE_CATEGORIES, _multi_set_log_probabilities
from cuhkx.sequence_ctc import sequence_ctc_permutation_scores
from cuhkx.multi_calibration import temperature_pair

def export_test_evidence():
    os.makedirs('artifacts/clip_graph/v1_test', exist_ok=True)
    
    univtg_path = Path("artifacts/univtg-official/model_best.ckpt").resolve()
    os.environ["CUHKX_UNIVTG_CHECKPOINT"] = str(univtg_path)
    
    print("Loading test features...")
    features_path = Path("artifacts/features/stage2_test_64w_limu9_skeleton.npz")
    features = FeatureSet.load(features_path)
    
    print("Loading test CSV table...")
    paths = discover_dataset()
    _, test_df, _ = load_tables(paths)
    test_df = test_df.set_index('qa_id')
    
    print("Loading trial_03 model checkpoint...")
    checkpoint_path = Path("artifacts/models/univtg_ctc_search_20260902/laptop/trial_03.pt")
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    shared_state = state['heads']['shared']
    arch = shared_state['architecture']
    
    # Clean arch
    for key in ['decoder', 'visual_temporal_encoder', 'independent_visual_projections', 'visual_temporal_encoder_contract']:
        arch.pop(key, None)
        
    model = SharedCategoryMISTHead(**arch)
    filtered_state = {}
    for k, v in shared_state['state_dict'].items():
        if k.startswith("visual_input_norms"):
            continue
        filtered_state[k] = v
        
    model.load_state_dict(filtered_state, strict=False)
    model.multi_calibration = shared_state.get("multi_calibration")
    model.eval()
    
    test_evidence = {}
    print("Extracting test evidence...")
    
    with torch.inference_mode():
        for i in tqdm(range(len(features.qa_ids))):
            qa_id = features.qa_ids[i]
            cat = features.categories[i]
            
            video = torch.from_numpy(features.video[i:i+1]).float()
            text = torch.from_numpy(features.text[i:i+1]).float()
            mask = torch.from_numpy(features.modality_mask[i:i+1]).bool()
            
            if cat in SINGLE_CHOICE_CATEGORIES:
                logits = model.forward_classification(cat, video, text, mask)[0].numpy()
                probs = np.exp(logits) / np.sum(np.exp(logits))
                test_evidence[qa_id] = {
                    'parent_logits': logits,
                    'parent_probs': probs
                }
            elif cat == "multi":
                opt_logits, card_logits = model.forward_multi(video, text, mask)
                opt_logits = opt_logits[0]
                card_logits = card_logits[0]
                
                opt_t, count_t = temperature_pair(model.multi_calibration)
                calibrated_opt = (opt_logits / opt_t).numpy()
                
                set_scores = _multi_set_log_probabilities(
                    opt_logits.unsqueeze(0) / opt_t, 
                    card_logits.unsqueeze(0) / count_t
                )[0].numpy()
                
                test_evidence[qa_id] = {
                    'parent_opt_logits': opt_logits.numpy(),
                    'parent_calibrated_opt': calibrated_opt,
                    'parent_card_logits': card_logits.numpy(),
                    'parent_set_scores': set_scores
                }
            elif cat == "sequence":
                seq_logits = model.forward_sequence(video, text, mask)[0]
                perm_scores = sequence_ctc_permutation_scores(seq_logits.unsqueeze(0))[0].numpy()
                test_evidence[qa_id] = {
                    'parent_seq_logits': seq_logits.numpy(),
                    'parent_perm_scores': perm_scores
                }
                
    np.save('artifacts/clip_graph/v1_test/parent_evidence_raw.npy', test_evidence)
    test_df.to_csv('artifacts/clip_graph/v1_test/test_set.csv')
    print("Finished extracting test evidence!")

if __name__ == "__main__":
    export_test_evidence()
