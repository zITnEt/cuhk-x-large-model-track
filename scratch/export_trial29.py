import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from cuhkx.stage2_head import _load_saved_shared_head, _multi_set_log_probabilities, FeatureSet
from cuhkx.sequence_ctc import sequence_ctc_permutation_scores

def export_evidence():
    print("Loading manifest...")
    manifest = json.load(open('kaggle_output/manifest.json'))
    val_qas = np.array(manifest['validation_qa_ids'])
    
    print("Loading V-JEPA features...")
    # stage2_train_vjepa.npz contains the training features including the validation fold
    features = FeatureSet.load(Path('artifacts/kaggle_vjepa_features/stage2_train_vjepa.npz'))
    
    # We don't need to subset FeatureSet, just loop over it!
    print("Loading Trial 29 model...")
    ckpt = torch.load('kaggle_output/search_output/trial_29.pt', map_location='cpu', weights_only=True)
    arch = dict(ckpt['heads']['shared']['architecture'])
    arch.pop('independent_visual_projections', None)
    arch.pop('visual_temporal_encoder', None)
    arch.pop('visual_temporal_encoder_contract', None)
    ckpt['heads']['shared']['architecture'] = arch
    model = _load_saved_shared_head(ckpt['heads']['shared']).eval()
    model.multi_calibration = ckpt['heads']['shared'].get('multi_calibration') # ensure it's loaded
    
    evidence = {}
    
    print("Extracting evidence...")
    with torch.inference_mode():
        for i in tqdm(range(len(features.qa_ids))):
            qa_id = features.qa_ids[i]
            if qa_id not in val_qas:
                continue
                
            cat = features.categories[i]
            
            # Prepare inputs
            video = torch.from_numpy(features.video[i:i+1]).float()
            text = torch.from_numpy(features.text[i:i+1]).float()
            mask = torch.from_numpy(features.modality_mask[i:i+1]).bool()
            
            kwargs = {}
            if features.vjepa_video is not None:
                kwargs['vjepa_video'] = torch.from_numpy(features.vjepa_video[i:i+1]).float()
                
            if cat in ["single", "emotion", "combination", "object_interaction"]:
                logits = model(video, text, mask, **kwargs)[0].numpy()
                probs = np.exp(logits) / np.sum(np.exp(logits))
                evidence[qa_id] = {
                    'parent_logits': logits,
                    'parent_probs': probs
                }
                
            elif cat == "multi":
                opt_logits, card_logits, summary = model.forward_multi(video, text, mask, **kwargs)
                opt_logits = opt_logits[0]
                card_logits = card_logits[0]
                
                from cuhkx.multi_calibration import temperature_pair
                opt_t, count_t = temperature_pair(model.multi_calibration)
                
                calibrated_opt = (opt_logits / opt_t).numpy()
                set_scores = _multi_set_log_probabilities(
                    opt_logits.unsqueeze(0) / opt_t, 
                    card_logits.unsqueeze(0) / count_t
                )[0].numpy()
                
                evidence[qa_id] = {
                    'parent_opt_logits': opt_logits.numpy(),
                    'parent_calibrated_opt': calibrated_opt,
                    'parent_card_logits': card_logits.numpy(),
                    'parent_set_scores': set_scores
                }
                
            elif cat == "sequence":
                seq_logits = model.forward_sequence(video, text, mask, **kwargs)[0]
                perm_scores = sequence_ctc_permutation_scores(seq_logits.unsqueeze(0), model.sequence_decoder)[0].numpy()
                
                evidence[qa_id] = {
                    'parent_seq_logits': seq_logits.numpy(),
                    'parent_perm_scores': perm_scores
                }
                
    np.save('artifacts/kaggle_vjepa_features/trial29_evidence.npy', evidence)
    print("Saved evidence successfully.")
    
if __name__ == "__main__":
    export_evidence()
