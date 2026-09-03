"""Load and verify the original, separately installed LIMU-BERT encoder.

This does not replace the current handcrafted IMU cache or train the QA head.
Upstream files and weights live under third_party/limu_bert_original.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import torch

CHECKPOINTS = ("uci", "hhar", "motion", "shoaib")
UPSTREAM_REVISION = "decffee7ecb4e2e5d7244b1a759cb80b752dc6c2"
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "third_party" / "limu_bert_original"


def verify_files(root: Path = DEFAULT_ROOT) -> dict:
    """Check every installed source/weight file before importing or loading it."""
    root = Path(root).resolve()
    manifest_path = root / "installation.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"LIMU-BERT is not installed at {root}. Run scripts/setup_limu_bert.py first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["revision"] != UPSTREAM_REVISION:
        raise ValueError("Unexpected LIMU-BERT source revision; reinstall the pinned version.")
    for relative, expected in manifest["sha256"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Invalid installed file path: {relative}")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Missing or modified LIMU-BERT file: {relative}")
    return manifest


def _upstream_package(root: Path) -> ModuleType:
    # A private package name avoids upstream's generic `models`, `utils`, and
    # `config` names colliding with InternVideo2 or other notebook imports.
    name = "_cuhkx_limu_" + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, root / "__init__.py", submodule_search_locations=[str(root)]
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load LIMU-BERT package from {root}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def load_encoder(
    checkpoint: str = "uci", *, root: Path = DEFAULT_ROOT, device: str = "cpu"
) -> torch.nn.Module:
    """Return the frozen original Transformer, with strict pretrained loading.

    Input: float32 [batch, time <= 120, 6], already normalized as required by
    the selected checkpoint, ordered acceleration XYZ then gyroscope XYZ.
    Output: [batch, time, 72]. No resampling, pooling or unit conversion occurs.
    """
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"Choose a checkpoint from {CHECKPOINTS}, got {checkpoint!r}")
    root = Path(root).resolve()
    verify_files(root)
    upstream = _upstream_package(root)
    config_data = json.loads((root / "config/limu_bert.json").read_text())["base_v1"]
    config = upstream.PretrainModelConfig.from_json(config_data)
    model = upstream.LIMUBertModel4Pretrain(config, output_embed=True)
    checkpoint_path = root / f"saved/pretrain_base_{checkpoint}_20_120/{checkpoint}.pt"
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.transformer.to(device=device, dtype=torch.float32).eval().requires_grad_(False)


def verify_installation(root: Path = DEFAULT_ROOT, *, device: str = "auto") -> dict:
    """Run real checkpoint inference; compare CUDA against CPU when available."""
    root = Path(root).resolve()
    manifest = verify_files(root)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator().manual_seed(42)
    windows = torch.randn(2, 120, 6, generator=generator) * 0.1
    windows[:, :, 2] += 1.0
    results = {}
    for checkpoint in CHECKPOINTS:
        encoder = load_encoder(checkpoint, root=root)
        with torch.inference_mode():
            reference = encoder(windows)
            if reference.shape != (2, 120, 72) or not torch.isfinite(reference).all():
                raise RuntimeError(f"Invalid encoder output: {checkpoint}")
            if torch.allclose(reference[0], reference[1]):
                raise RuntimeError(f"Encoder ignores different input windows: {checkpoint}")
            torch.testing.assert_close(reference[:1], encoder(windows[:1]))
            encoder.to(device)
            actual = encoder(windows.to(device)).cpu()
            torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-4)
        results[checkpoint] = {
            "output_shape": list(actual.shape),
            "encoder_parameters": sum(p.numel() for p in encoder.parameters()),
            "checkpoint_sha256": manifest["sha256"][
                f"saved/pretrain_base_{checkpoint}_20_120/{checkpoint}.pt"
            ],
            "strict_load": True,
            "finite_outputs": True,
            "batch_independence_verified": True,
            "max_cpu_device_difference": float((actual - reference).abs().max()),
        }
    return {
        "model": "original LIMU-BERT (SenSys 2021)",
        "revision": UPSTREAM_REVISION,
        "root": str(root),
        "torch": torch.__version__,
        "device": device,
        "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        "training_started": False,
        "checkpoints": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = verify_installation(args.root, device=args.device)
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
