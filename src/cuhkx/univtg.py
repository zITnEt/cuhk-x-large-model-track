from __future__ import annotations

import argparse
import os
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

UNIVTG_VISUAL_ENCODER = "univtg_clip_b32_4m_frozen"
UNIVTG_CHECKPOINT_SHA256 = "a424606712954c445d006754f49c8728870f76d274cf8f30dc6d37783586afff"
UNIVTG_CHECKPOINT_BYTES = 151_708_299
UNIVTG_GOOGLE_DRIVE_FOLDER = (
    "https://drive.google.com/drive/folders/1-eGata6ZPV0A1BBsZpYyIooos9yjMx2f"
)
UNIVTG_VIDEO_DIMENSION = 512
UNIVTG_INPUT_DIMENSION = 514
UNIVTG_HIDDEN_DIMENSION = 512
UNIVTG_ATTENTION_HEADS = 8
UNIVTG_ENCODER_LAYERS = 4
UNIVTG_FEEDFORWARD_DIMENSION = 1024
UNIVTG_INPUT_DROPOUT = 0.5
UNIVTG_PRETRAINING_CORPUS = "4M temporal annotations"

_OFFICIAL_PREFIXES = (
    "module.input_vid_proj.",
    "module.token_type_embeddings.",
    "module.transformer.encoder.layers.",
)


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_univtg_checkpoint_candidates() -> tuple[Path, ...]:
    project_root = Path(__file__).resolve().parents[2]
    candidates: list[Path] = []
    configured = os.environ.get("CUHKX_UNIVTG_CHECKPOINT")
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend(
        (
            project_root / "artifacts" / "univtg-official" / "model_best.ckpt",
            project_root / "third_party" / "univtg" / "model_best.ckpt",
            Path("/kaggle/input/cuhkx-stage2-training-assets/univtg_model_best.ckpt"),
            Path("/kaggle/input/cuhkx-stage2-training-assets/model_best.ckpt"),
        )
    )
    return tuple(candidates)


def resolve_univtg_checkpoint(checkpoint: str | Path | None = None) -> Path:
    candidates = (Path(checkpoint).expanduser(),) if checkpoint is not None else (
        default_univtg_checkpoint_candidates()
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(
        "Official UniVTG checkpoint not found. Run scripts/setup_univtg.py or set "
        f"CUHKX_UNIVTG_CHECKPOINT. Searched: {searched}"
    )


def verify_univtg_checkpoint(checkpoint: str | Path | None = None) -> dict[str, object]:
    path = resolve_univtg_checkpoint(checkpoint)
    size = path.stat().st_size
    if size != UNIVTG_CHECKPOINT_BYTES:
        raise ValueError(
            f"UniVTG checkpoint size mismatch: expected {UNIVTG_CHECKPOINT_BYTES}, got {size}"
        )
    digest = _file_sha256(path)
    if digest != UNIVTG_CHECKPOINT_SHA256:
        raise ValueError(
            "UniVTG checkpoint SHA-256 mismatch: the official 4M CLIP-B/32 checkpoint is required"
        )
    return {
        "path": str(path),
        "sha256": digest,
        "bytes": size,
        "encoder": UNIVTG_VISUAL_ENCODER,
        "pretraining": UNIVTG_PRETRAINING_CORPUS,
        "frozen": True,
    }


@lru_cache(maxsize=2)
def _official_encoder_state(checkpoint_path: str) -> dict[str, torch.Tensor]:
    path = Path(checkpoint_path)
    verify_univtg_checkpoint(path)
    # The official archive stores argparse.Namespace under ``opt``. It is data,
    # not executable code, and is explicitly allow-listed while weights_only stays on.
    with torch.serialization.safe_globals([argparse.Namespace]):
        archive = torch.load(path, map_location="cpu", weights_only=True)
    if set(archive) != {"model", "optimizer", "lr_scheduler", "epoch", "opt"}:
        raise ValueError("Unexpected UniVTG checkpoint container")
    options = archive["opt"]
    expected_options = {
        # The training loader appends the two endpoint features before model build.
        "v_feat_dim": UNIVTG_INPUT_DIMENSION,
        "ctx_mode": "video_tef",
        "hidden_dim": UNIVTG_HIDDEN_DIMENSION,
        "enc_layers": UNIVTG_ENCODER_LAYERS,
        "dim_feedforward": UNIVTG_FEEDFORWARD_DIMENSION,
        "nheads": UNIVTG_ATTENTION_HEADS,
        "n_input_proj": 2,
        "position_embedding": "sine",
        "pre_norm": False,
    }
    for name, expected in expected_options.items():
        actual = getattr(options, name, None)
        if actual != expected:
            raise ValueError(
                f"Unexpected UniVTG option {name}: expected {expected!r}, got {actual!r}"
            )

    official = archive["model"]
    selected = {
        name.removeprefix("module."): value.detach().clone()
        for name, value in official.items()
        if name.startswith(_OFFICIAL_PREFIXES)
    }
    expected_count = 8 + 1 + UNIVTG_ENCODER_LAYERS * 12
    if len(selected) != expected_count:
        raise ValueError(
            "Unexpected UniVTG encoder tensor count: "
            f"expected {expected_count}, got {len(selected)}"
        )
    return selected


class _UniVTGLinearLayer(nn.Module):
    """Exact video projector block used by the released UniVTG checkpoint."""

    def __init__(self, input_dimension: int, output_dimension: int, *, relu: bool) -> None:
        super().__init__()
        self.relu = relu
        self.LayerNorm = nn.LayerNorm(input_dimension)
        self.net = nn.Sequential(
            nn.Dropout(UNIVTG_INPUT_DROPOUT),
            nn.Linear(input_dimension, output_dimension),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.net(self.LayerNorm(inputs))
        return torch.nn.functional.relu(outputs, inplace=False) if self.relu else outputs


class _UniVTGEncoderLayer(nn.Module):
    """Post-norm UniVTG encoder layer, including its checkpoint-compatible names."""

    def __init__(self) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            UNIVTG_HIDDEN_DIMENSION,
            UNIVTG_ATTENTION_HEADS,
            dropout=0.0,
            batch_first=True,
        )
        self.linear1 = nn.Linear(UNIVTG_HIDDEN_DIMENSION, UNIVTG_FEEDFORWARD_DIMENSION)
        self.linear2 = nn.Linear(UNIVTG_FEEDFORWARD_DIMENSION, UNIVTG_HIDDEN_DIMENSION)
        self.norm1 = nn.LayerNorm(UNIVTG_HIDDEN_DIMENSION)
        self.norm2 = nn.LayerNorm(UNIVTG_HIDDEN_DIMENSION)

    def forward(
        self,
        source: torch.Tensor,
        position: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        query_key = source + position
        attended = self.self_attn(
            query_key,
            query_key,
            value=source,
            key_padding_mask=padding_mask,
            need_weights=False,
        )[0]
        source = self.norm1(source + attended)
        feedforward = self.linear2(torch.nn.functional.gelu(self.linear1(source)))
        return self.norm2(source + feedforward)


class _UniVTGTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            [_UniVTGEncoderLayer() for _ in range(UNIVTG_ENCODER_LAYERS)]
        )

    def forward(
        self,
        source: torch.Tensor,
        position: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        for layer in self.encoder.layers:
            source = layer(source, position, padding_mask)
        return source


def _position_embedding_sine(valid: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # UniVTG uses cumulative valid-token positions normalized to 2*pi.
    positions = valid.cumsum(1, dtype=torch.float32)
    positions = positions / (positions[:, -1:] + 1e-6) * (2 * torch.pi)
    indices = torch.arange(
        UNIVTG_HIDDEN_DIMENSION,
        dtype=torch.float32,
        device=valid.device,
    )
    frequencies = 10_000 ** (
        2 * torch.div(indices, 2, rounding_mode="floor") / UNIVTG_HIDDEN_DIMENSION
    )
    angles = positions[:, :, None] / frequencies
    encoding = torch.stack((angles[:, :, 0::2].sin(), angles[:, :, 1::2].cos()), dim=3)
    return encoding.flatten(2).to(dtype=dtype)


def _temporal_endpoint_features(
    windows: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    starts = torch.arange(windows, device=device, dtype=torch.float32) / windows
    ends = starts + 1.0 / windows
    return torch.stack((starts, ends), dim=1).to(dtype=dtype)


class FrozenUniVTGVisualEncoder(nn.Module):
    """Frozen UniVTG video projector and temporal Transformer for four visual streams."""

    def __init__(self, checkpoint: str | Path | None = None) -> None:
        super().__init__()
        path = resolve_univtg_checkpoint(checkpoint)
        self.checkpoint_path = str(path)
        self.input_vid_proj = nn.Sequential(
            _UniVTGLinearLayer(UNIVTG_INPUT_DIMENSION, UNIVTG_HIDDEN_DIMENSION, relu=True),
            _UniVTGLinearLayer(
                UNIVTG_HIDDEN_DIMENSION,
                UNIVTG_HIDDEN_DIMENSION,
                relu=False,
            ),
        )
        self.token_type_embeddings = nn.Embedding(2, UNIVTG_HIDDEN_DIMENSION)
        self.transformer = _UniVTGTransformer()
        incompatible = self.load_state_dict(_official_encoder_state(str(path)), strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise ValueError("Official UniVTG encoder weights did not load strictly")
        self.requires_grad_(False)
        super().train(False)

    def train(self, mode: bool = True) -> FrozenUniVTGVisualEncoder:
        # The released projector contains 0.5 dropout and encoder stochastic depth.
        # Frozen transfer must keep both disabled even when the parent head trains.
        super().train(False)
        return self

    def forward(self, video: torch.Tensor, modality_mask: torch.Tensor) -> torch.Tensor:
        if video.ndim != 4 or video.shape[-1] != UNIVTG_VIDEO_DIMENSION:
            raise ValueError("UniVTG expects visual windows [B,M,T,512]")
        if modality_mask.shape != video.shape[:2]:
            raise ValueError("UniVTG modality mask does not match the visual streams")
        batch, modalities, windows, _ = video.shape
        if windows <= 0:
            raise ValueError("UniVTG requires at least one temporal window")
        sequences = video.reshape(batch * modalities, windows, UNIVTG_VIDEO_DIMENSION)
        valid = modality_mask.reshape(batch * modalities, 1).expand(-1, windows)
        safe_valid = valid.clone()
        safe_valid[~safe_valid.any(dim=1), 0] = True
        endpoint_features = _temporal_endpoint_features(
            windows,
            device=video.device,
            dtype=video.dtype,
        )
        endpoint_features = endpoint_features.unsqueeze(0).expand(batch * modalities, -1, -1)
        sequences = torch.cat((sequences, endpoint_features), dim=-1)
        sequences = sequences.masked_fill(~valid[..., None], 0)
        with torch.no_grad():
            projected = self.input_vid_proj(sequences)
            video_type = torch.ones_like(safe_valid, dtype=torch.long)
            projected = projected + self.token_type_embeddings(video_type)
            position = _position_embedding_sine(safe_valid, projected.dtype)
            contextualized = self.transformer(projected, position, ~safe_valid)
        contextualized = contextualized.reshape(
            batch,
            modalities,
            windows,
            UNIVTG_HIDDEN_DIMENSION,
        )
        return contextualized.masked_fill(~valid.reshape(batch, modalities, windows)[..., None], 0)


def univtg_contract() -> dict[str, object]:
    return {
        "encoder": UNIVTG_VISUAL_ENCODER,
        "checkpoint_sha256": UNIVTG_CHECKPOINT_SHA256,
        "checkpoint_bytes": UNIVTG_CHECKPOINT_BYTES,
        "video_dimension": UNIVTG_VIDEO_DIMENSION,
        "temporal_endpoint_features": 2,
        "hidden_dimension": UNIVTG_HIDDEN_DIMENSION,
        "attention_heads": UNIVTG_ATTENTION_HEADS,
        "encoder_layers": UNIVTG_ENCODER_LAYERS,
        "feedforward_dimension": UNIVTG_FEEDFORWARD_DIMENSION,
        "pretraining": UNIVTG_PRETRAINING_CORPUS,
        "frozen": True,
    }
