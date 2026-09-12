"""Frozen NTU120 joint USDRL encoder with strict, checksum-verified loading."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .usdrl_backbone import DSTE

SKELETON_ENCODER = "usdrl_ntu120_xsub_joint_temporal_h36m_v1"
EMBED_DIM = 1024
UPSTREAM_REVISION = "0b4d60c3430a6e777eda85790c29c1bc0cbfbe98"
OFFICIAL_FOLDER = (
    "https://1drv.ms/f/c/70b7af2ab29b610a/EunghjVEskhLg-EjsvDP5YYBN64xadRlxy156frKyvHs0Q"
)
OFFICIAL_FILE = "Pretrained_weights/checkpoint/ntu120/xsub/ntu120_xs_joint_dste.pth.tar"
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[2] / "artifacts/models/usdrl/encoder.pt"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_backbone():
    return DSTE(
        t_input_size=150,
        s_input_size=192,
        hidden_size=EMBED_DIM,
        num_head=1,
        num_layer=2,
        alpha=0.5,
        gap=4,
        spatial_tokens=50,
    )


def backbone_state(checkpoint):
    state = checkpoint.get("state_dict", checkpoint.get("backbone_state"))
    if not isinstance(state, dict):
        raise ValueError("Expected an official state_dict or a prepared backbone_state")
    result = {}
    for key, value in state.items():
        key = key.removeprefix("module.")
        if "backbone_state" in checkpoint:
            result[key] = value
        elif key.startswith("backbone."):
            result[key.removeprefix("backbone.")] = value
    if not result:
        raise ValueError("No USDRL backbone weights found; refusing random initialization")
    if any(not isinstance(v, torch.Tensor) or not torch.isfinite(v).all() for v in result.values()):
        raise ValueError("Checkpoint contains invalid backbone tensors")
    return result


def prepare_checkpoint(source: Path, output: Path):
    """Validate the downloaded author checkpoint and strip training/projector state.

    The recorded hash identifies the locally supplied file; it is not an
    author-published checksum or independent proof of its provenance.
    """
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("Prepared weights already exist; choose a new output")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    state = backbone_state(checkpoint)
    model = build_backbone()
    model.load_state_dict(state, strict=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone_state": state}, output)
    manifest = {
        "encoder": SKELETON_ENCODER,
        "upstream_revision": UPSTREAM_REVISION,
        "official_folder": OFFICIAL_FOLDER,
        "official_file": OFFICIAL_FILE,
        "source_file": source.name,
        "source_sha256": sha256(source),
        "checkpoint_sha256": sha256(output),
        "source_epoch": checkpoint.get("epoch"),
        "parameters": sum(p.numel() for p in model.parameters()),
        "input": [3, 64, 25, 2],
        "temporal_dimension": EMBED_DIM,
    }
    output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_encoder(checkpoint=DEFAULT_CHECKPOINT, *, device="cpu"):
    checkpoint = Path(checkpoint)
    manifest = json.loads(checkpoint.with_suffix(".json").read_text())
    if (
        manifest.get("encoder") != SKELETON_ENCODER
        or manifest.get("upstream_revision") != UPSTREAM_REVISION
    ):
        raise ValueError("USDRL checkpoint provenance does not match this adapter")
    if sha256(checkpoint) != manifest["checkpoint_sha256"]:
        raise ValueError("USDRL checkpoint checksum mismatch")
    model = build_backbone()
    model.load_state_dict(
        backbone_state(torch.load(checkpoint, map_location="cpu", weights_only=True)), strict=True
    )
    return model.to(device).eval().requires_grad_(False)


def temporal_features(model, inputs):
    if inputs.ndim != 5 or inputs.shape[1:] != (3, 64, 25, 2):
        raise ValueError("USDRL expects [B,3,64,25,2] native 3D joints")
    n, c, t, v, m = inputs.shape
    jt = inputs.permute(0, 2, 4, 3, 1).reshape(n, t, m * v * c)
    js = inputs.permute(0, 4, 3, 2, 1).reshape(n, m * v, t * c)
    # These tokens preserve time. Spatial tokens index joints, not timestamps;
    # do not interpolate that axis and label it a temporal representation.
    return model(jt, js)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    print(json.dumps(prepare_checkpoint(args.source, args.output), indent=2))
