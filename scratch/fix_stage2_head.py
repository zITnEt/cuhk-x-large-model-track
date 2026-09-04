import re
import sys

def patch_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
        
    # 1. Update _fit_shared_categories device loading
    content = re.sub(
        r'text = _normalized_feature_tensor\(features\.text, device=device\)\n\s*modality_mask = torch\.from_numpy\(features\.modality_mask\)\.bool\(\)\.to\(device\)',
        r'text = _normalized_feature_tensor(features.text, device=device)\n    modality_mask = torch.from_numpy(features.modality_mask).bool().to(device)\n\n    vjepa_video = None\n    if hasattr(features, "vjepa_video") and features.vjepa_video is not None:\n        vjepa_video = _normalized_feature_tensor(features.vjepa_video, device=device)\n',
        content
    )
    
    # 3. Fix _batched_forward multi
    content = re.sub(
        r'option_logits, cardinality_logits = _batched_forward\([\s]*model\.forward_multi,[\s]*batch_size,[\s]*category_video, category_text, category_modalities[\s]*\)',
        r'if category_vjepa is not None:\n                    option_logits, cardinality_logits = _batched_forward(\n                        lambda v, t, m, vj: model.forward_multi(v, t, m, vjepa_video=vj), batch_size,\n                        category_video, category_text, category_modalities, category_vjepa\n                    )\n                else:\n                    option_logits, cardinality_logits = _batched_forward(\n                        model.forward_multi, batch_size,\n                        category_video, category_text, category_modalities\n                    )',
        content
    )

    # 9. Fix training sequence forward
    content = re.sub(
        r'window_scores = model\.forward_sequence\([\s]*training_video, text\[batch\], training_modality_mask[\s]*\)',
        r'window_scores = model.forward_sequence(training_video, text[batch], training_modality_mask, vjepa_video=training_vjepa)',
        content
    )
    
    # 10. Fix training sequence rdrop
    content = re.sub(
        r'second_scores = model\.forward_sequence\([\s]*video\[batch\], text\[batch\], training_modality_mask[\s]*\)',
        r'second_scores = model.forward_sequence(video[batch], text[batch], training_modality_mask, vjepa_video=training_vjepa)',
        content
    )

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
        
    print("Patch complete")

if __name__ == '__main__':
    patch_file('src/cuhkx/stage2_head.py')
