import sys

def patch_debug(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    target = """            # Add embedding before storing
            visual_emb = self.modality_embedding[None, :visual_modalities, None, :]
            visual_temp = temporal_encoding[None, None, :, :]
            fused_visual = fused_visual + visual_emb + visual_temp"""
            
    replacement = """            # Add embedding before storing
            visual_emb = self.modality_embedding[None, :visual_modalities, None, :]
            visual_temp = temporal_encoding[None, None, :, :]
            print(f"DEBUG: fused_visual={fused_visual.shape}, visual_emb={visual_emb.shape}, visual_temp={visual_temp.shape}")
            fused_visual = fused_visual + visual_emb + visual_temp"""

    content = content.replace(target, replacement)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
        
if __name__ == '__main__':
    patch_debug('src/cuhkx/stage2_head.py')
