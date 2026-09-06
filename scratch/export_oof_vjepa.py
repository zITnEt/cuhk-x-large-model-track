import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from cuhkx.data import discover_dataset, load_tables
from cuhkx.stage2_head import SharedCategoryMISTHead, FeatureSet, SINGLE_CHOICE_CATEGORIES, _multi_set_log_probabilities
from cuhkx.sequence_ctc import sequence_ctc_permutation_scores
from cuhkx.multi_calibration import temperature_pair

def export_oof_evidence():
    os.makedirs('artifacts/clip_graph/v2_vjepa_oof', exist_ok=True)
    
    print("Loading local manifest for validation split...")
    with open("local_manifest.json", "r") as f:
        manifest = json.load(f)
    val_qa_ids = set(manifest["validation_qa_ids"])
    
    print("Loading train/val features...")
    features_path = Path("artifacts/features/stage2_train_vjepa.npz")
    features = FeatureSet.load(features_path)
    
    print("Loading CSV table...")
    paths = discover_dataset()
    train_df, _, _ = load_tables(paths)
    train_df = train_df.set_index('qa_id')
    
    print("Loading final continuation model checkpoint...")
    checkpoint_path = Path("artifacts/models/vjepa_ctc_local_continuation/final_200e.pt")
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    shared_state = state['heads']['shared']
    arch = shared_state['architecture']
        
    model = SharedCategoryMISTHead(**arch)
    model.load_state_dict(shared_state['state_dict'], strict=True)
    model.multi_calibration = shared_state.get("multi_calibration")
    model.eval()
    
    oof_evidence = {}
    print("Extracting OOF evidence...")
    
    with torch.inference_mode():
        for i in tqdm(range(len(features.qa_ids))):
            qa_id = features.qa_ids[i]
            if qa_id not in val_qa_ids:
                continue
                
            cat = features.categories[i]
            
            video = torch.from_numpy(features.video[i:i+1]).float()
            text = torch.from_numpy(features.text[i:i+1]).float()
            mask = torch.from_numpy(features.modality_mask[i:i+1]).bool()
            
            vjepa_video = None
            if hasattr(features, "vjepa_video") and features.vjepa_video is not None:
                vjepa_video = torch.from_numpy(features.vjepa_video[i:i+1]).float()
            
            if cat in SINGLE_CHOICE_CATEGORIES:
                logits = model.forward_classification(cat, video, text, mask, vjepa_video=vjepa_video)[0].numpy()
                probs = np.exp(logits) / np.sum(np.exp(logits))
                oof_evidence[qa_id] = {
                    'parent_logits': logits,
                    'parent_probs': probs
                }
            elif cat == "multi":
                opt_logits, card_logits = model.forward_multi(video, text, mask, vjepa_video=vjepa_video)
                opt_logits = opt_logits[0]
                card_logits = card_logits[0]
                
                opt_t, count_t = temperature_pair(model.multi_calibration)
                calibrated_opt = (opt_logits / opt_t).numpy()
                
                set_scores = _multi_set_log_probabilities(
                    opt_logits.unsqueeze(0) / opt_t, 
                    card_logits.unsqueeze(0) / count_t
                )[0].numpy()
                
                oof_evidence[qa_id] = {
                    'parent_opt_logits': opt_logits.numpy(),
                    'parent_calibrated_opt': calibrated_opt,
                    'parent_card_logits': card_logits.numpy(),
                    'parent_set_scores': set_scores
                }
            elif cat == "sequence":
                seq_logits = model.forward_sequence(video, text, mask, vjepa_video=vjepa_video)[0]
                perm_scores = sequence_ctc_permutation_scores(seq_logits.unsqueeze(0))[0].numpy()
                oof_evidence[qa_id] = {
                    'parent_seq_logits': seq_logits.numpy(),
                    'parent_perm_scores': perm_scores
                }
                
    np.save('artifacts/clip_graph/v2_vjepa_oof/parent_evidence_raw.npy', oof_evidence)
    print(f"Extracted {len(oof_evidence)} OOF evidences!")

if __name__ == "__main__":
    export_oof_evidence()
