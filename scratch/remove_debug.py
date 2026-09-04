import sys

def patch_debug(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    target = """            print(f"DEBUG: fused_visual={fused_visual.shape}, visual_emb={visual_emb.shape}, visual_temp={visual_temp.shape}")"""
            
    content = content.replace(target, "")
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
        
if __name__ == '__main__':
    patch_debug('src/cuhkx/stage2_head.py')
