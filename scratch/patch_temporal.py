import sys

def patch_temporal_encoding(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    target = """        temporal_encoding = _sinusoidal_temporal_encoding(
            32,
            self.config["hidden_dimension"],"""
            
    replacement = """        temporal_encoding = _sinusoidal_temporal_encoding(
            video.shape[2],
            self.config["hidden_dimension"],"""

    if target in content:
        content = content.replace(target, replacement)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        print("Patched temporal encoding back to video.shape[2]")
    else:
        print("Target not found")
        
if __name__ == '__main__':
    patch_temporal_encoding('src/cuhkx/stage2_head.py')
