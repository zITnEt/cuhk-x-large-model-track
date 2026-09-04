import sys
import re

def patch_featureset(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Add vjepa_video field to FeatureSet
    target_field = '    skeleton_contract: str = ""'
    replacement_field = '    skeleton_contract: str = ""\n    vjepa_video: np.ndarray | None = None'
    if 'vjepa_video: np.ndarray | None' not in content:
        content = content.replace(target_field, replacement_field)

    # 2. Add loading of vjepa_video in FeatureSet.load
    target_load = """            return cls(
                qa_ids=data["qa_ids"].astype(str),
                paths=data["paths"].astype(str),"""
    replacement_load = """            vjepa_video = data["vjepa_video"].astype(np.float32) if "vjepa_video" in data else None
            return cls(
                qa_ids=data["qa_ids"].astype(str),
                paths=data["paths"].astype(str),"""
    if 'vjepa_video = data["vjepa_video"]' not in content:
        content = content.replace(target_load, replacement_load)

    # 3. Pass it to constructor
    target_constructor = """                imu_contract=str(data.get("imu_contract", "")),
                skeleton_encoder=str(data.get("skeleton_encoder", "handcrafted")),
                skeleton_contract=str(data.get("skeleton_contract", "")),
            )"""
    replacement_constructor = """                imu_contract=str(data.get("imu_contract", "")),
                skeleton_encoder=str(data.get("skeleton_encoder", "handcrafted")),
                skeleton_contract=str(data.get("skeleton_contract", "")),
                vjepa_video=vjepa_video,
            )"""
    if 'vjepa_video=vjepa_video' not in content:
        content = content.replace(target_constructor, replacement_constructor)

    # 4. Handle subsetting in _select_feature_rows
    target_select = """        skeleton_encoder=features.skeleton_encoder,
        skeleton_contract=features.skeleton_contract,
    )"""
    replacement_select = """        skeleton_encoder=features.skeleton_encoder,
        skeleton_contract=features.skeleton_contract,
        vjepa_video=features.vjepa_video[mask] if features.vjepa_video is not None else None,
    )"""
    if 'vjepa_video=features.vjepa_video[mask]' not in content:
        content = content.replace(target_select, replacement_select)

    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print("FeatureSet patched.")

if __name__ == '__main__':
    patch_featureset('src/cuhkx/stage2_head.py')
