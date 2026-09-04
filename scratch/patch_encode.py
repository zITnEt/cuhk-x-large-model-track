import sys
import re

def patch_encode(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # We need to upsample fused_visual BEFORE adding temporal_encoding!
    # Let's find this block:
    #             fused_visual = self.visual_fusion_norm(h_iv + gate * h_vj)
    #         
    #         # Add embedding before storing
    #         visual_emb = self.modality_embedding[None, :visual_modalities, None, :]
    #         visual_temp = temporal_encoding[None, None, :, :]
    #         fused_visual = fused_visual + visual_emb + visual_temp
    
    target = """            # Add embedding before storing
            visual_emb = self.modality_embedding[None, :visual_modalities, None, :]
            visual_temp = temporal_encoding[None, None, :, :]
            fused_visual = fused_visual + visual_emb + visual_temp"""
            
    replacement = """            # Upsample fused visual from 32 to 64 windows to match IMU/Skeleton
            if fused_visual.shape[2] == 32 and video.shape[2] == 64:
                fused_visual = fused_visual.repeat_interleave(2, dim=2)
            
            # Add embedding before storing
            visual_emb = self.modality_embedding[None, :visual_modalities, None, :]
            visual_temp = temporal_encoding[None, None, :, :]
            fused_visual = fused_visual + visual_emb + visual_temp"""

    if target not in content:
        print("MISSING TARGET 1")
        
    content = content.replace(target, replacement)
    
    # Also fix memory_weights in _encode
    #         if visual_modalities:
    #             iv2_weights = window_scores[:, :visual_modalities, :]
    #             vjepa_weights = None
    #             if "vjepa" in self.config["visual_fusion_mode"]:
    #                 # Not actual window scores, just reuse iv2 weights for now since it's fused
    #                 pass
    #             memory_weights[:, :visual_modalities] = iv2_weights
    # Let's just fix it directly.
    target2 = """        if visual_modalities:
            # InternVideo2 has 32 windows now, but window_scores might be 64?
            pass"""
            
    # I need to see how memory_weights is populated for visual!
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print("Patched.")

if __name__ == '__main__':
    patch_encode('src/cuhkx/stage2_head.py')
