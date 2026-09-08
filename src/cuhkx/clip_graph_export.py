import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path('src').resolve()))

from cuhkx.data import discover_dataset, load_tables
from cuhkx.stage2_head import SharedCategoryMISTHead, FeatureSet, subject_validation_mask, SINGLE_CHOICE_CATEGORIES, _multi_set_log_probabilities
from cuhkx.sequence_ctc import sequence_ctc_permutation_scores
from cuhkx.multi_calibration import temperature_pair

PARENT_DIR = Path("../cuhk-x-large-model-track").resolve()

def export_validation_evidence():
    os.makedirs('artifacts/clip_graph/v1_experiment', exist_ok=True)
    
    univtg_path = (PARENT_DIR / "artifacts/univtg-official/model_best.ckpt").resolve()
    os.environ["CUHKX_UNIVTG_CHECKPOINT"] = str(univtg_path)
    
    print("Loading features...")
    features_path = PARENT_DIR / "artifacts/features/stage2_train_64w_limu9_skeleton.npz"
    features = FeatureSet.load(features_path)
    
    print("Loading CSV tables...")
    paths = discover_dataset()
    train_df, _, _ = load_tables(paths)
    train_df = train_df.set_index('qa_id')
    
    print("Loading parent model checkpoint...")
    checkpoint_path = PARENT_DIR / "artifacts/models/univtg_ctc_search_20260902/laptop/trial_03.pt"
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    shared_state = state['heads']['shared']
    arch = shared_state['architecture']
    
    if 'independent_visual_projections' in arch:
        del arch['independent_visual_projections']
    if 'visual_temporal_encoder' in arch:
        del arch['visual_temporal_encoder']
        
    model = SharedCategoryMISTHead(**arch)
    
    filtered_state = {}
    for k, v in shared_state['state_dict'].items():
        if 'independent_visual_projections' in k or 'visual_temporal_encoder' in k:
            continue
        filtered_state[k] = v
        
    model.load_state_dict(filtered_state, strict=False)
    
    # Crucially, restore multi_calibration from the checkpoint!
    model.multi_calibration = shared_state.get("multi_calibration")
    
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    validation_mask = subject_validation_mask(features.paths, seed=state['seed'])
    
    if "calibration_partition" in state:
        is_val = np.isin(features.qa_ids, state["calibration_partition"]["validation_qa_ids"])
        validation_mask = is_val

    all_evidence = {}
    
    batch_size = 64
    with torch.no_grad():
        for category in np.unique(features.categories):
            cat_mask = (features.categories == category) & validation_mask
            indices = np.where(cat_mask)[0]
            if len(indices) == 0:
                continue
                
            print(f"Evaluating {len(indices)} rows for {category}...")
            
            for start_idx in tqdm(range(0, len(indices), batch_size)):
                batch_indices = indices[start_idx:start_idx + batch_size]
                
                v = torch.from_numpy(features.video[batch_indices]).to(device)
                m = torch.from_numpy(features.modality_mask[batch_indices]).to(device)
                
                batch_qa_ids = features.qa_ids[batch_indices]
                
                if category in SINGLE_CHOICE_CATEGORIES:
                    t = torch.from_numpy(features.text[batch_indices]).to(device)
                    logits = model.forward_classification(category, v, t, m)
                    probs = logits.softmax(dim=1)
                    
                    for i, qa_id in enumerate(batch_qa_ids):
                        all_evidence[qa_id] = {
                            'qa_id': qa_id,
                            'category': category,
                            'parent_logits': logits[i].cpu().numpy(),
                            'parent_probs': probs[i].cpu().numpy(),
                        }
                elif category == "multi":
                    t = torch.from_numpy(features.text[batch_indices]).to(device)
                    opt_logits, card_logits = model.forward_multi(v, t, m)
                    opt_t, count_t = temperature_pair(model.multi_calibration)
                    set_scores = _multi_set_log_probabilities(opt_logits / opt_t, card_logits / count_t)
                    
                    for i, qa_id in enumerate(batch_qa_ids):
                        all_evidence[qa_id] = {
                            'qa_id': qa_id,
                            'category': category,
                            'parent_opt_logits': opt_logits[i].cpu().numpy(),
                            'parent_card_logits': card_logits[i].cpu().numpy(),
                            'parent_set_scores': set_scores[i].cpu().numpy(),
                            'parent_calibrated_opt': (opt_logits[i] / opt_t).cpu().numpy(),
                        }
                elif category == "sequence":
                    t = torch.from_numpy(features.text[batch_indices]).to(device)
                    window_scores = model.forward_sequence(v, t, m)
                    perm_scores = sequence_ctc_permutation_scores(window_scores)
                    
                    for i, qa_id in enumerate(batch_qa_ids):
                        all_evidence[qa_id] = {
                            'qa_id': qa_id,
                            'category': category,
                            'parent_window_scores': window_scores[i].cpu().numpy(),
                            'parent_perm_scores': perm_scores[i].cpu().numpy(),
                        }

    print("Saving parent evidence...")
    np.save('artifacts/clip_graph/v1_experiment/parent_evidence_raw.npy', all_evidence)
    
    val_qa_ids = features.qa_ids[validation_mask]
    val_df = train_df.loc[val_qa_ids].copy()
    val_df.to_csv('artifacts/clip_graph/v1_experiment/validation_set.csv')
    
    print("Done!")

if __name__ == "__main__":
    export_validation_evidence()
