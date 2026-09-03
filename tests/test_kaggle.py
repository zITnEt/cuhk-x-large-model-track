import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

from cuhkx.stage2 import STAGE2_MULTIMODAL_MODALITIES
from cuhkx.stage2_head import HEAD_FORMAT_VERSION

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_kaggle_notebook_verifies_local_source_without_training(tmp_path: Path) -> None:
    pytest.importorskip("scipy")
    limu_root = PROJECT_ROOT / "third_party/limu_bert_original"
    if not (limu_root / "installation.json").is_file():
        pytest.skip("Run scripts/setup_limu_bert.py for the offline checkpoint integration test")
    notebook = json.loads((PROJECT_ROOT / "kaggle/stage2-head-training.ipynb").read_text())
    source = "\n\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    )
    assert "RUN_TRAINING = False" in source
    assert "RUN_TRAINING = True" not in source.replace(
        "print('Verification complete. Set RUN_TRAINING = True and save a new version to train.')",
        "",
    )
    compile(source, "kaggle-notebook", "exec")

    assets = tmp_path / "assets"
    working = tmp_path / "working"
    assets.mkdir()
    working.mkdir()
    with tarfile.open(assets / "cuhkx_project.tar.gz", "w:gz") as archive:
        for path in (PROJECT_ROOT / "src/cuhkx").glob("*.py"):
            archive.add(path, arcname=f"src/cuhkx/{path.name}")
        for path in limu_root.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                relative = path.relative_to(limu_root).as_posix()
                archive.add(path, arcname=f"third_party/limu_bert_original/{relative}")
    np.savez_compressed(
        assets / "stage2_train_64w_imu_skeleton.npz",
        qa_ids=np.asarray(["q1"]),
        paths=np.asarray(["HAU/user1/clip"]),
        categories=np.asarray(["single"]),
        video=np.zeros((1, 6, 64, 512), dtype=np.float16),
        text=np.zeros((1, 4, 512), dtype=np.float16),
        modality_mask=np.ones((1, 6), dtype=bool),
        modalities=np.asarray(STAGE2_MULTIMODAL_MODALITIES),
    )
    source = source.replace(
        "/kaggle/input/cuhkx-stage2-training-assets", assets.as_posix()
    ).replace("/kaggle/working", working.as_posix())
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = "-1"
    environment["PYTORCH_NVML_BASED_CUDA_CHECK"] = "0"
    completed = subprocess.run(
        [sys.executable, "-c", source],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    verification = json.loads((working / "architecture_verification.json").read_text())
    assert verification["head_format_version"] == HEAD_FORMAT_VERSION
    assert verification["forward_backward_verified"] is True
    assert verification["shared_query_decoder"] is True
    assert verification["architecture"]["temporal_encoder_layers"] == 0
    assert verification["architecture"]["visual_temporal_encoder"] == "none"
    assert verification["window_temporal_encoders"] == 0
    assert verification["temporal_encoder_groups"] == []
    assert verification["source_sha256"] == hashlib.sha256(
        (PROJECT_ROOT / "src/cuhkx/stage2_head.py").read_bytes()
    ).hexdigest()
    assert not list(working.glob("*.pt"))
    limu = json.loads((working / "limu_bert_verification.json").read_text())
    assert limu["training_started"] is False
    assert set(limu["checkpoints"]) == {"uci", "hhar", "motion", "shoaib"}
    for result in limu["checkpoints"].values():
        assert result["strict_load"] and result["finite_outputs"]
        assert result["output_shape"] == [2, 120, 72]
