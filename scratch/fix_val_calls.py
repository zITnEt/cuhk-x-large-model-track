import sys
import re

def fix_val_calls(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # The calls to _shared_validation_report are spread across multiple lines.
    target_call = """_shared_validation_report(
            model,
            features,
            validation,
            video,
            text,
            modality_mask,
            option_mask,
            targets,
            hyperparameters,
            batch_size=batch_size,"""
            
    replacement_call = """_shared_validation_report(
            model,
            features,
            validation,
            video,
            text,
            modality_mask,
            option_mask,
            targets,
            hyperparameters,
            batch_size=batch_size,
            vjepa_video=vjepa_video,"""
            
    content = content.replace(target_call, replacement_call)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)

if __name__ == '__main__':
    fix_val_calls('src/cuhkx/stage2_head.py')
