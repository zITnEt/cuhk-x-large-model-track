import sys

def patch_validation_report(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Update function signature
    target_sig = """def _shared_validation_report(
    model: SharedCategoryMISTHead,
    features: FeatureSet,
    validation: np.ndarray,
    video: torch.Tensor,
    text: torch.Tensor,
    modality_mask: torch.Tensor,
    option_mask: torch.Tensor,
    targets: torch.Tensor,
    hyperparameters: dict[str, float],
    batch_size: int = HEAD_TRAINING_BATCH_SIZE,
) -> dict[str, dict[str, Any]]:"""

    replacement_sig = """def _shared_validation_report(
    model: SharedCategoryMISTHead,
    features: FeatureSet,
    validation: np.ndarray,
    video: torch.Tensor,
    text: torch.Tensor,
    modality_mask: torch.Tensor,
    option_mask: torch.Tensor,
    targets: torch.Tensor,
    hyperparameters: dict[str, float],
    batch_size: int = HEAD_TRAINING_BATCH_SIZE,
    vjepa_video: torch.Tensor | None = None,
) -> dict[str, dict[str, Any]]:"""

    content = content.replace(target_sig, replacement_sig)

    # 2. Update calls to _shared_validation_report
    # There are two calls in _fit_shared_categories
    target_call1 = """        best_report = _shared_validation_report(
            model, features, validation, video, text, modality_mask, option_mask,
            targets, hyperparameters, batch_size=batch_size,
        )"""
    
    replacement_call1 = """        best_report = _shared_validation_report(
            model, features, validation, video, text, modality_mask, option_mask,
            targets, hyperparameters, batch_size=batch_size, vjepa_video=vjepa_video,
        )"""
        
    target_call2 = """        report = _shared_validation_report(
            model, features, validation, video, text, modality_mask, option_mask,
            targets, hyperparameters, batch_size=batch_size,
        )"""
        
    replacement_call2 = """        report = _shared_validation_report(
            model, features, validation, video, text, modality_mask, option_mask,
            targets, hyperparameters, batch_size=batch_size, vjepa_video=vjepa_video,
        )"""

    content = content.replace(target_call1, replacement_call1)
    content = content.replace(target_call2, replacement_call2)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
        
    print("Validation report patched.")

if __name__ == '__main__':
    patch_validation_report('src/cuhkx/stage2_head.py')
