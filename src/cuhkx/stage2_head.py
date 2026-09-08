from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from .data import discover_dataset, load_tables, resolve_video_files
from .stage2 import (
    DEFAULT_UPSTREAM_REVISION,
    DEFAULT_WINDOWS,
    GUMBEL_WINDOW_CATEGORIES,
    MULTI_COMBINATION_LABELS,
    MULTI_COMBINATIONS,
    SEQUENCE_PERMUTATION_LABELS,
    SEQUENCE_PERMUTATIONS,
    STAGE2_MODALITIES,
    TEMPORAL_WINDOWS,
    Stage2Backend,
    decode_option_scores,
    model_id,
    normalize_features,
    relaxed_window_pool,
    windows_for_category,
)
from .submission import build_submission, validate_frame

FEATURE_FORMAT_VERSION = 6
HEAD_FORMAT_VERSION = 17
MEDIA_CACHE_FORMAT_VERSION = 2
DEFAULT_SEARCH_POINTS = 50
DEFAULT_HEAD_EPOCHS = 200
HYPERPARAMETER_RANGES = {
    "classification_learning_rate": (5e-3, 3e-2),
    "multi_learning_rate": (2e-3, 3e-2),
    "sequence_learning_rate": (2e-3, 2e-2),
    "weight_decay": (0.0, 1e-2),
    "adapter_regularization": (1e-4, 3e-3),
    "scale_regularization": (1e-5, 5e-4),
    "temporal_regularization": (1e-5, 5e-4),
    "gumbel_temperature": (2.5e-1, 5.0),
}
MULTI_TO_INDEX = {label: index for index, label in enumerate(MULTI_COMBINATION_LABELS)}
SEQUENCE_TO_INDEX = {label: index for index, label in enumerate(SEQUENCE_PERMUTATION_LABELS)}
TRAINABLE_CATEGORIES = (
    "single",
    "multi",
    "emotion",
    "combination",
    "object_interaction",
    "sequence",
)


@dataclass(frozen=True)
class FeatureSet:
    qa_ids: np.ndarray
    paths: np.ndarray
    categories: np.ndarray
    answers: np.ndarray
    video: np.ndarray
    modality_mask: np.ndarray
    text: np.ndarray
    multi_text: np.ndarray
    sequence_text: np.ndarray
    option_mask: np.ndarray
    targets: np.ndarray
    windows: int
    window_counts: np.ndarray
    default_windows: int
    temporal_windows: int
    modalities: tuple[str, ...]

    @classmethod
    def load(cls, path: Path) -> FeatureSet:
        with np.load(path, allow_pickle=False) as data:
            version = int(data["format_version"].item())
            if version != FEATURE_FORMAT_VERSION:
                raise ValueError(f"Unsupported Stage 2 feature format: {version}")
            modalities = tuple(data["modalities"].astype(str).tolist())
            if modalities != STAGE2_MODALITIES:
                raise ValueError(
                    f"Expected Stage 2 modalities {STAGE2_MODALITIES}, found {modalities}"
                )
            video = data["video"].astype(np.float32)
            modality_mask = data["modality_mask"].astype(bool)
            if video.ndim != 4 or video.shape[1] != len(modalities):
                raise ValueError("Expected video features shaped [question, modality, window, dim]")
            if modality_mask.shape != video.shape[:2]:
                raise ValueError("Stage 2 modality mask does not match video features")
            stored_windows = int(data["windows"].item())
            default_windows = int(data["default_windows"].item())
            temporal_windows = int(data["temporal_windows"].item())
            if stored_windows != video.shape[2]:
                raise ValueError("Stored Stage 2 window count does not match video features")
            if min(default_windows, temporal_windows) <= 0:
                raise ValueError("Stage 2 sampling window counts must be positive")
            if max(default_windows, temporal_windows) > stored_windows:
                raise ValueError("Stage 2 sampling window counts exceed stored video features")
            window_counts = data["window_counts"].astype(np.int64)
            if window_counts.shape != (video.shape[0],):
                raise ValueError("Stage 2 window counts do not match video features")
            if (window_counts <= 0).any() or (window_counts > video.shape[2]).any():
                raise ValueError("Stage 2 window counts are outside the stored feature range")
            categories = data["categories"].astype(str)
            expected_counts = np.asarray(
                [
                    windows_for_category(
                        category,
                        default_windows=default_windows,
                        temporal_windows=temporal_windows,
                    )
                    for category in categories
                ],
                dtype=np.int64,
            )
            if not np.array_equal(window_counts, expected_counts):
                raise ValueError("Stage 2 window counts do not match question categories")
            text = data["text"].astype(np.float32)
            multi_text = data["multi_text"].astype(np.float32)
            sequence_text = data["sequence_text"].astype(np.float32)
            option_mask = data["option_mask"].astype(bool)
            targets = data["targets"].astype(np.float32)
            expected_text_shape = (video.shape[0], 4, video.shape[-1])
            if text.shape != expected_text_shape:
                raise ValueError("Expected Stage 2 text features shaped [question, 4 options, dim]")
            expected_multi_shape = (
                video.shape[0],
                len(MULTI_COMBINATIONS),
                video.shape[-1],
            )
            if multi_text.shape != expected_multi_shape:
                raise ValueError(
                    "Expected Stage 2 multi text features shaped [question, 15 candidates, dim]"
                )
            expected_sequence_shape = (
                video.shape[0],
                len(SEQUENCE_PERMUTATIONS),
                video.shape[-1],
            )
            if sequence_text.shape != expected_sequence_shape:
                raise ValueError(
                    "Expected Stage 2 sequence text features shaped [question, 24 candidates, dim]"
                )
            if option_mask.shape != text.shape[:2]:
                raise ValueError("Stage 2 option mask does not match text features")
            if targets.shape != (video.shape[0], 4):
                raise ValueError("Stage 2 targets must contain four option indicators")
            return cls(
                qa_ids=data["qa_ids"].astype(str),
                paths=data["paths"].astype(str),
                categories=categories,
                answers=data["answers"].astype(str),
                video=video,
                modality_mask=modality_mask,
                text=text,
                multi_text=multi_text,
                sequence_text=sequence_text,
                option_mask=option_mask,
                targets=targets,
                windows=stored_windows,
                window_counts=window_counts,
                default_windows=default_windows,
                temporal_windows=temporal_windows,
                modalities=modalities,
            )


def _target_vector(answer: str) -> np.ndarray:
    selected = set(str(answer).strip().upper())
    return np.asarray([float(letter in selected) for letter in "ABCD"], dtype=np.float32)


def _videos_by_modality(videos: list[Path]) -> dict[str, Path]:
    wanted = {name.casefold(): name for name in STAGE2_MODALITIES}
    indexed: dict[str, Path] = {}
    for video in videos:
        canonical = wanted.get(video.parent.name.casefold())
        if canonical is not None:
            indexed[canonical] = video
    return indexed


def _encode_modalities(
    backend: Stage2Backend,
    videos: list[Path],
    *,
    windows: int,
) -> tuple[np.ndarray, np.ndarray]:
    indexed = _videos_by_modality(videos)
    encoded: dict[str, np.ndarray] = {}
    for modality in STAGE2_MODALITIES:
        path = indexed.get(modality)
        if path is not None:
            encoded[modality] = backend.encode_video(path, windows=windows)
    if not encoded:
        raise FileNotFoundError("No supported Stage 2 visual modality is available")

    example = next(iter(encoded.values()))
    features = np.zeros(
        (len(STAGE2_MODALITIES), windows, example.shape[-1]),
        dtype=np.float32,
    )
    mask = np.zeros(len(STAGE2_MODALITIES), dtype=bool)
    for index, modality in enumerate(STAGE2_MODALITIES):
        if modality in encoded:
            features[index] = encoded[modality]
            mask[index] = True
    return features, mask


def extract_features(
    split: str,
    *,
    output: Path,
    windows: int = DEFAULT_WINDOWS,
    temporal_windows: int = TEMPORAL_WINDOWS,
    dtype: str = "bf16",
    data_dir: str | Path | None = None,
) -> Path:
    from tqdm import tqdm

    if output.suffix.casefold() != ".npz":
        output = output.with_suffix(".npz")
    paths = discover_dataset(data_dir)
    train, test, _ = load_tables(paths)
    table = train if split == "train" else test
    backend = Stage2Backend.load(dtype=dtype)
    storage_windows = max(windows, temporal_windows)
    video_cache: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    media_cache_dir = output.parent / f"{output.stem}_media_cache"
    media_cache_dir.mkdir(parents=True, exist_ok=True)

    video_rows: list[np.ndarray] = []
    modality_masks: list[np.ndarray] = []
    text_rows: list[np.ndarray] = []
    multi_text_rows: list[np.ndarray] = []
    sequence_text_rows: list[np.ndarray] = []
    option_masks: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    answers: list[str] = []
    window_counts: list[int] = []

    for _, row in tqdm(table.iterrows(), total=len(table), desc=f"Stage 2 {split}"):
        media_key = str(row["path"])
        row_windows = windows_for_category(
            row["category"],
            default_windows=windows,
            temporal_windows=temporal_windows,
        )
        cache_id = (media_key, row_windows)
        if cache_id not in video_cache:
            cache_key = sha256(
                f"{MEDIA_CACHE_FORMAT_VERSION}|{model_id()}|{row_windows}|{media_key}".encode()
            ).hexdigest()[:24]
            cache_file = media_cache_dir / f"{cache_key}.npz"
            if cache_file.exists():
                with np.load(cache_file, allow_pickle=False) as cached:
                    cached_video = cached["video"].astype(np.float32)
                    cached_mask = cached["modality_mask"].astype(bool)
                    expected_shape = (len(STAGE2_MODALITIES), row_windows)
                    if cached_video.shape[:2] != expected_shape:
                        raise ValueError(f"Invalid Stage 2 media cache shape: {cache_file}")
                    if cached_mask.shape != (len(STAGE2_MODALITIES),):
                        raise ValueError(f"Invalid Stage 2 media cache mask: {cache_file}")
                    video_cache[cache_id] = cached_video, cached_mask
            else:
                videos = resolve_video_files(paths, media_key)
                video_cache[cache_id] = _encode_modalities(
                    backend,
                    videos,
                    windows=row_windows,
                )
                video, modality_mask = video_cache[cache_id]
                temporary = cache_file.with_suffix(".tmp.npz")
                np.savez_compressed(
                    temporary,
                    video=video.astype(np.float16),
                    modality_mask=modality_mask,
                )
                temporary.replace(cache_file)
        video, modality_mask = video_cache[cache_id]
        padded_video = np.zeros(
            (len(STAGE2_MODALITIES), storage_windows, video.shape[-1]),
            dtype=np.float32,
        )
        padded_video[:, :row_windows] = video
        video_rows.append(padded_video)
        modality_masks.append(modality_mask)
        window_counts.append(row_windows)

        category = str(row["category"]).strip().casefold()
        labels, encoded = backend.encode_options(row)
        padded = np.zeros((4, encoded.shape[1]), dtype=np.float32)
        option_mask = np.zeros(4, dtype=bool)
        for label, feature in zip(labels, encoded, strict=True):
            index = ord(label) - ord("A")
            padded[index] = feature
            option_mask[index] = True
        text_rows.append(padded)
        option_masks.append(option_mask)

        multi_padded = np.zeros(
            (len(MULTI_COMBINATIONS), encoded.shape[1]),
            dtype=np.float32,
        )
        if category == "multi":
            candidate_labels, candidate_features = backend.encode_multi_combinations(row)
            if candidate_labels != MULTI_COMBINATION_LABELS:
                raise ValueError("Unexpected Stage 2 multi candidate ordering")
            multi_padded[:] = candidate_features
        multi_text_rows.append(multi_padded)

        sequence_padded = np.zeros(
            (len(SEQUENCE_PERMUTATIONS), encoded.shape[1]),
            dtype=np.float32,
        )
        if category == "sequence":
            candidate_labels, candidate_features = backend.encode_sequence_permutations(row)
            if candidate_labels != SEQUENCE_PERMUTATION_LABELS:
                raise ValueError("Unexpected Stage 2 sequence candidate ordering")
            sequence_padded[:] = candidate_features
        sequence_text_rows.append(sequence_padded)
        answer = str(row.get("answer", ""))
        answers.append(answer)
        targets.append(_target_vector(answer))

    stacked_modality_masks = np.stack(modality_masks)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        format_version=np.asarray(FEATURE_FORMAT_VERSION, dtype=np.int64),
        split=np.asarray(split),
        model_id=np.asarray(model_id()),
        upstream_revision=np.asarray(DEFAULT_UPSTREAM_REVISION),
        windows=np.asarray(storage_windows, dtype=np.int64),
        window_counts=np.asarray(window_counts, dtype=np.int64),
        default_windows=np.asarray(windows, dtype=np.int64),
        temporal_windows=np.asarray(temporal_windows, dtype=np.int64),
        modalities=np.asarray(STAGE2_MODALITIES),
        qa_ids=table["qa_id"].astype(str).to_numpy(dtype=str),
        paths=table["path"].astype(str).to_numpy(dtype=str),
        categories=table["category"].astype(str).to_numpy(dtype=str),
        answers=np.asarray(answers),
        video=np.stack(video_rows).astype(np.float16),
        modality_mask=stacked_modality_masks,
        text=np.stack(text_rows).astype(np.float16),
        multi_text=np.stack(multi_text_rows).astype(np.float16),
        sequence_text=np.stack(sequence_text_rows).astype(np.float16),
        option_mask=np.stack(option_masks),
        targets=np.stack(targets).astype(np.float32),
    )
    modality_counts = {
        modality: int(stacked_modality_masks[:, index].sum())
        for index, modality in enumerate(STAGE2_MODALITIES)
    }
    print(
        json.dumps(
            {
                "split": split,
                "questions": len(table),
                "unique_clips": int(table["path"].nunique()),
                "video_encodings": len(video_cache),
                "default_windows": windows,
                "temporal_windows": temporal_windows,
                "stored_windows": storage_windows,
                "modality_counts": modality_counts,
                "output": str(output),
            },
            indent=2,
        )
    )
    return output


def subject_from_path(value: str) -> str:
    for part in str(value).replace("\\", "/").split("/"):
        if re.fullmatch(r"user\d+", part, flags=re.IGNORECASE):
            return part.casefold()
    return str(value).casefold()


def subject_validation_mask(
    paths: np.ndarray, *, seed: int = 42, fraction: float = 0.2
) -> np.ndarray:
    subjects = np.asarray([subject_from_path(item) for item in paths])
    unique = np.unique(subjects)
    if len(unique) < 2:
        raise ValueError("At least two subjects are required for held-out validation")
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    count = max(1, min(len(unique) - 1, int(round(len(unique) * fraction))))
    return np.isin(subjects, unique[:count])


def _masked_modality_weights(mask: Any, gate_logits: Any) -> Any:
    expanded = gate_logits.unsqueeze(0).expand(mask.shape[0], -1)
    return expanded.masked_fill(~mask, float("-inf")).softmax(dim=1)


def _multimodal_logits(
    video: Any,
    text: Any,
    modality_mask: Any,
    weight: Any,
    logit_scale: Any,
    bias: Any,
    gate_logits: Any,
    temporal_scale: Any,
) -> Any:
    import torch

    sim = torch.einsum("nmwd,nod->nmow", video, text)
    scaled_sim = sim * temporal_scale.exp()[None, :, None, None]
    attn = scaled_sim.softmax(dim=-1)
    attended_video = torch.einsum("nmow,nmwd->nmod", attn, video)
    interaction = attended_video * text[:, None, :, :]
    per_modality = (interaction * weight[None, :, None, :]).sum(dim=-1)
    per_modality = per_modality * logit_scale.exp()[None, :, None] + bias[None, :, None]
    gates = _masked_modality_weights(modality_mask, gate_logits)
    return (per_modality * gates[:, :, None]).sum(dim=1)


def _multimodal_window_logits(
    video: Any,
    text: Any,
    modality_mask: Any,
    weight: Any,
    logit_scale: Any,
    bias: Any,
    gate_logits: Any,
    temporal_scale: Any,
) -> Any:
    interaction = video[:, :, :, None, :] * text[:, None, None, :, :]
    per_modality = (interaction * weight[None, :, None, None, :]).sum(dim=-1)
    per_modality = per_modality * logit_scale.exp()[None, :, None, None] + bias[None, :, None, None]
    gates = _masked_modality_weights(modality_mask, gate_logits)
    return (per_modality * gates[:, :, None, None]).sum(dim=1)


def _classification_logits(
    video: Any,
    text: Any,
    modality_mask: Any,
    parameters: tuple[Any, ...],
    category: str,
    *,
    gumbel_temperature: float,
    sample_gumbel: bool,
) -> Any:
    """Apply the category-specific temporal pooling used by classification heads."""
    if category in GUMBEL_WINDOW_CATEGORIES:
        window_logits = _multimodal_window_logits(
            video,
            text,
            modality_mask,
            *parameters,
        )
        return _gumbel_softmax_window_pool(
            window_logits,
            temperature=gumbel_temperature,
            sample_gumbel=sample_gumbel,
        )
    return _multimodal_logits(video, text, modality_mask, *parameters)


def _gumbel_softmax_window_pool(
    window_logits: Any,
    *,
    temperature: float,
    sample_gumbel: bool,
) -> Any:
    """Use Eq. 6.79 weights to average each option's window logits."""
    import torch

    if window_logits.ndim != 3 or window_logits.shape[1] <= 0:
        raise ValueError("Gumbel pooling expects [batch, window, option] logits")
    if temperature <= 0:
        raise ValueError("Gumbel-softmax temperature must be positive")
    option_windows = window_logits.transpose(1, 2)
    if sample_gumbel:
        epsilon = torch.finfo(option_windows.dtype).eps
        uniform = torch.rand_like(option_windows).clamp(min=epsilon, max=1.0 - epsilon)
        noise = -torch.log(-torch.log(uniform))
        selector_logits = option_windows + noise
    else:
        selector_logits = option_windows
    weights = torch.softmax(selector_logits / temperature, dim=-1)
    return (weights * option_windows).sum(dim=-1)


def _exact_predictions(logits: Any, mask: Any, category: str, threshold: float = 0.5) -> Any:
    import torch

    if category == "multi":
        predictions = (logits.sigmoid() >= threshold) & mask
        empty = ~predictions.any(dim=1)
        if empty.any():
            fallback = logits.masked_fill(~mask, float("-inf")).argmax(dim=1)
            predictions[empty, fallback[empty]] = True
        return predictions
    chosen = logits.masked_fill(~mask, float("-inf")).argmax(dim=1)
    return torch.nn.functional.one_hot(chosen, num_classes=4).bool()


def _validation_accuracy(
    logits: Any,
    mask: Any,
    targets: Any,
    category: str,
    threshold: float = 0.5,
) -> float:
    predicted = _exact_predictions(logits, mask, category, threshold=threshold)
    expected = targets.bool() & mask
    return float((predicted == expected).all(dim=1).float().mean().item())


def _selected_video_windows(
    features: FeatureSet,
    selected: np.ndarray,
    category: str,
) -> np.ndarray:
    counts = np.unique(features.window_counts[selected])
    if counts.shape != (1,):
        raise ValueError(f"Category {category} has inconsistent window counts: {counts.tolist()}")
    return features.video[selected, :, : int(counts[0]), :]


def _pairwise_pool_windows(video: np.ndarray) -> np.ndarray:
    """Average consecutive windows while preserving the embedding dimension."""
    windows = video.shape[-2]
    if windows % 2:
        raise ValueError("Consecutive-pair pooling requires an even window count")
    paired_shape = (*video.shape[:-2], windows // 2, 2, video.shape[-1])
    return video.reshape(paired_shape).mean(axis=-2)


def _pool_windows_to_segments(video: np.ndarray, *, segments: int = 4) -> np.ndarray:
    """Pool a uniformly sampled timeline into consecutive temporal segments."""
    windows = video.shape[-2]
    if segments <= 0 or windows % segments:
        raise ValueError("Window count must be divisible by the temporal segment count")
    pooled_shape = (*video.shape[:-2], segments, windows // segments, video.shape[-1])
    return video.reshape(pooled_shape).mean(axis=-2)


def _sequence_target_indices(answers: np.ndarray) -> np.ndarray:
    indices: list[int] = []
    for answer in answers:
        canonical = str(answer).strip().upper()
        if canonical not in SEQUENCE_TO_INDEX:
            raise ValueError(f"Expected a four-option sequence, found {answer!r}")
        indices.append(SEQUENCE_TO_INDEX[canonical])
    return np.asarray(indices, dtype=np.int64)


def _multi_target_indices(answers: np.ndarray) -> np.ndarray:
    indices: list[int] = []
    for answer in answers:
        raw = str(answer).strip().upper()
        canonical = "".join(sorted(raw))
        if len(set(raw)) != len(raw) or canonical not in MULTI_TO_INDEX:
            raise ValueError(f"Expected a non-empty combination of options A-D, found {answer!r}")
        indices.append(MULTI_TO_INDEX[canonical])
    return np.asarray(indices, dtype=np.int64)


def _decode_multi_combination(logits: np.ndarray) -> str:
    if logits.shape != (len(MULTI_COMBINATION_LABELS),):
        raise ValueError("Multi decoding expects one score for each of the 15 candidates")
    return MULTI_COMBINATION_LABELS[int(logits.argmax())]


def _decode_sequence_candidate(logits: np.ndarray) -> str:
    if logits.shape != (len(SEQUENCE_PERMUTATION_LABELS),):
        raise ValueError("Sequence decoding expects one score for each of the 24 candidates")
    return SEQUENCE_PERMUTATION_LABELS[int(logits.argmax())]


def _monotonic_permutation_scores(window_logits: Any) -> Any:
    """Score every action order using its best strictly increasing timestamps."""
    import torch

    if window_logits.ndim != 3 or window_logits.shape[-1] != 4:
        raise ValueError("Sequence scoring expects [batch, window, 4] logits")
    if window_logits.shape[1] < 4:
        raise ValueError("Sequence scoring needs at least four temporal windows")

    permutation_scores = []
    for permutation in SEQUENCE_PERMUTATIONS:
        dynamic = window_logits[:, :, permutation[0]]
        for option in permutation[1:]:
            prefix = torch.cummax(dynamic, dim=1).values
            strict_prefix = torch.cat(
                [
                    torch.full_like(prefix[:, :1], float("-inf")),
                    prefix[:, :-1],
                ],
                dim=1,
            )
            dynamic = strict_prefix + window_logits[:, :, option]
        permutation_scores.append(dynamic.max(dim=1).values)
    return torch.stack(permutation_scores, dim=1)


def _numpy_monotonic_permutation_scores(window_logits: np.ndarray) -> np.ndarray:
    """NumPy inference equivalent of `_monotonic_permutation_scores`."""
    if window_logits.ndim != 2 or window_logits.shape[1] != 4:
        raise ValueError("Sequence scoring expects [window, 4] logits")
    if window_logits.shape[0] < 4:
        raise ValueError("Sequence scoring needs at least four temporal windows")

    permutation_scores = np.empty(len(SEQUENCE_PERMUTATIONS), dtype=np.float32)
    for index, permutation in enumerate(SEQUENCE_PERMUTATIONS):
        dynamic = window_logits[:, permutation[0]].copy()
        for option in permutation[1:]:
            prefix = np.maximum.accumulate(dynamic)
            strict_prefix = np.concatenate([np.asarray([-np.inf], dtype=prefix.dtype), prefix[:-1]])
            dynamic = strict_prefix + window_logits[:, option]
        permutation_scores[index] = dynamic.max()
    return permutation_scores


def _initial_parameters(modalities: int, dimension: int, device: str) -> tuple[Any, ...]:
    import torch

    weight = torch.nn.Parameter(torch.ones((modalities, dimension), device=device))
    logit_scale = torch.nn.Parameter(torch.full((modalities,), float(np.log(10.0)), device=device))
    bias = torch.nn.Parameter(torch.zeros(modalities, device=device))
    gate_logits = torch.nn.Parameter(torch.zeros(modalities, device=device))
    temporal_scale = torch.nn.Parameter(
        torch.full((modalities,), float(np.log(10.0)), device=device)
    )
    return weight, logit_scale, bias, gate_logits, temporal_scale


def _capture_state(parameters: tuple[Any, ...]) -> dict[str, Any]:
    weight, logit_scale, bias, gate_logits, temporal_scale = parameters
    return {
        "weight": weight.detach().cpu().clone(),
        "logit_scale": logit_scale.detach().cpu().clone(),
        "bias": bias.detach().cpu().clone(),
        "gate_logits": gate_logits.detach().cpu().clone(),
        "temporal_scale": temporal_scale.detach().cpu().clone(),
    }


def _state_weights(state: dict[str, Any]) -> list[float]:
    import torch

    return torch.softmax(state["gate_logits"].float(), dim=0).tolist()


def _fit_classification_category(
    features: FeatureSet,
    category: str,
    validation: np.ndarray,
    *,
    epochs: int,
    hyperparameters: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    if category == "multi":
        raise ValueError("Multi uses the dedicated hybrid subset head")
    selected = features.categories == category
    video = normalize_features(_selected_video_windows(features, selected, category))
    text = normalize_features(features.text[selected])
    modality_mask = features.modality_mask[selected]
    option_mask = features.option_mask[selected]
    targets = features.targets[selected]
    val = validation[selected]
    if not val.any() or val.all():
        raise ValueError(f"Category {category} needs both train and validation subjects")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    video_t = torch.from_numpy(video).float().to(device)
    text_t = torch.from_numpy(text).float().to(device)
    modality_mask_t = torch.from_numpy(modality_mask).bool().to(device)
    option_mask_t = torch.from_numpy(option_mask).bool().to(device)
    targets_t = torch.from_numpy(targets).float().to(device)
    train_t = torch.from_numpy(~val).bool().to(device)
    val_t = torch.from_numpy(val).bool().to(device)

    parameters = _initial_parameters(video.shape[1], video.shape[-1], device)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=hyperparameters["classification_learning_rate"],
        weight_decay=hyperparameters["weight_decay"],
    )

    best_accuracy = -1.0
    best_threshold = 0.5
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    stale = 0
    epochs_trained = 0
    for epoch in range(epochs):
        epochs_trained = epoch + 1
        logits = _classification_logits(
            video_t,
            text_t,
            modality_mask_t,
            parameters,
            category,
            gumbel_temperature=hyperparameters["gumbel_temperature"],
            sample_gumbel=True,
        )
        target_index = targets_t.argmax(dim=1)
        loss = torch.nn.functional.cross_entropy(
            logits[train_t].masked_fill(~option_mask_t[train_t], float("-inf")),
            target_index[train_t],
        )
        weight, logit_scale, _, _, temporal_scale = parameters
        loss = loss + hyperparameters["adapter_regularization"] * (weight - 1.0).square().mean()
        loss = (
            loss
            + hyperparameters["scale_regularization"] * (logit_scale - np.log(10.0)).square().mean()
        )
        loss = (
            loss
            + hyperparameters["temporal_regularization"]
            * (temporal_scale - np.log(10.0)).square().mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            validation_logits = _classification_logits(
                video_t,
                text_t,
                modality_mask_t,
                parameters,
                category,
                gumbel_temperature=hyperparameters["gumbel_temperature"],
                sample_gumbel=False,
            )
            accuracy = _validation_accuracy(
                validation_logits[val_t],
                option_mask_t[val_t],
                targets_t[val_t],
                category,
            )
            threshold = 0.5
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_threshold = threshold
            best_state = _capture_state(parameters)
            best_epoch = epoch + 1
            stale = 0
        else:
            stale += 1
            if stale >= 20:
                break

    assert best_state is not None
    best_state["threshold"] = float(best_threshold)
    temporal_pooling = "gumbel_softmax" if category in GUMBEL_WINDOW_CATEGORIES else "attention"
    best_state["temporal_pooling"] = temporal_pooling
    if category in GUMBEL_WINDOW_CATEGORIES:
        best_state["gumbel_temperature"] = hyperparameters["gumbel_temperature"]
    return best_state, {
        "rows": int(selected.sum()),
        "validation_rows": int(val.sum()),
        "validation_exact_accuracy": best_accuracy,
        "threshold": float(best_threshold),
        "temporal_pooling": temporal_pooling,
        "gumbel_temperature": (
            hyperparameters["gumbel_temperature"] if category in GUMBEL_WINDOW_CATEGORIES else None
        ),
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "modality_weights": dict(zip(features.modalities, _state_weights(best_state), strict=True)),
    }


def _fit_multi_category(
    features: FeatureSet,
    validation: np.ndarray,
    *,
    epochs: int,
    hyperparameters: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    selected = features.categories == "multi"
    video = normalize_features(_selected_video_windows(features, selected, "multi"))
    candidate_text = normalize_features(features.multi_text[selected])
    modality_mask = features.modality_mask[selected]
    if not features.option_mask[selected].all():
        raise ValueError("Multi training requires options A-D")
    target_indices = _multi_target_indices(features.answers[selected])
    val = validation[selected]
    if not val.any() or val.all():
        raise ValueError("Category multi needs both train and validation subjects")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    video_t = torch.from_numpy(video).float().to(device)
    candidate_text_t = torch.from_numpy(candidate_text).float().to(device)
    modality_mask_t = torch.from_numpy(modality_mask).bool().to(device)
    target_indices_t = torch.from_numpy(target_indices).long().to(device)
    train_t = torch.from_numpy(~val).bool().to(device)
    val_t = torch.from_numpy(val).bool().to(device)

    parameters = _initial_parameters(video.shape[1], video.shape[-1], device)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=hyperparameters["multi_learning_rate"],
        weight_decay=hyperparameters["weight_decay"],
    )

    best_accuracy = -1.0
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    stale = 0
    epochs_trained = 0
    for epoch in range(epochs):
        epochs_trained = epoch + 1
        logits = _multimodal_logits(
            video_t,
            candidate_text_t,
            modality_mask_t,
            *parameters,
        )
        loss = torch.nn.functional.cross_entropy(logits[train_t], target_indices_t[train_t])
        weight, logit_scale, _, _, temporal_scale = parameters
        loss = loss + hyperparameters["adapter_regularization"] * (weight - 1.0).square().mean()
        loss = (
            loss
            + hyperparameters["scale_regularization"] * (logit_scale - np.log(10.0)).square().mean()
        )
        loss = (
            loss
            + hyperparameters["temporal_regularization"]
            * (temporal_scale - np.log(10.0)).square().mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            validation_logits = _multimodal_logits(
                video_t,
                candidate_text_t,
                modality_mask_t,
                *parameters,
            )
            accuracy = float(
                (validation_logits[val_t].argmax(dim=1) == target_indices_t[val_t])
                .float()
                .mean()
                .item()
            )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = _capture_state(parameters)
            best_epoch = epoch + 1
            stale = 0
        else:
            stale += 1
            if stale >= 20:
                break

    assert best_state is not None
    best_state["threshold"] = 0.5
    best_state["decoder"] = "fifteen_text_option_classification"
    best_state["temporal_pooling"] = "attention"
    return best_state, {
        "rows": int(selected.sum()),
        "validation_rows": int(val.sum()),
        "validation_exact_accuracy": best_accuracy,
        "threshold": 0.5,
        "decoder": "fifteen_text_option_classification",
        "classes": len(MULTI_COMBINATIONS),
        "temporal_pooling": "attention",
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "modality_weights": dict(zip(features.modalities, _state_weights(best_state), strict=True)),
    }


def _fit_sequence_category(
    features: FeatureSet,
    validation: np.ndarray,
    *,
    epochs: int,
    hyperparameters: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    import torch

    selected = features.categories == "sequence"
    video = normalize_features(_selected_video_windows(features, selected, "sequence"))
    text = normalize_features(features.text[selected])
    modality_mask = features.modality_mask[selected]
    option_mask = features.option_mask[selected]
    if not option_mask.all():
        raise ValueError("Sequence permutation training requires all four options")
    target_indices = _sequence_target_indices(features.answers[selected])
    val = validation[selected]
    if not val.any() or val.all():
        raise ValueError("Category sequence needs both train and validation subjects")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    video_t = torch.from_numpy(video).float().to(device)
    text_t = torch.from_numpy(text).float().to(device)
    modality_mask_t = torch.from_numpy(modality_mask).bool().to(device)
    target_indices_t = torch.from_numpy(target_indices).long().to(device)
    train_t = torch.from_numpy(~val).bool().to(device)
    val_t = torch.from_numpy(val).bool().to(device)

    parameters = _initial_parameters(video.shape[1], video.shape[-1], device)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=hyperparameters["sequence_learning_rate"],
        weight_decay=hyperparameters["weight_decay"],
    )

    best_accuracy = -1.0
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    stale = 0
    epochs_trained = 0
    for epoch in range(epochs):
        epochs_trained = epoch + 1
        window_scores = _multimodal_window_logits(
            video_t,
            text_t,
            modality_mask_t,
            *parameters,
        )
        permutation_scores = _monotonic_permutation_scores(window_scores)
        loss = torch.nn.functional.cross_entropy(
            permutation_scores[train_t], target_indices_t[train_t]
        )
        weight, logit_scale, _, _, temporal_scale = parameters
        loss = loss + hyperparameters["adapter_regularization"] * (weight - 1.0).square().mean()
        loss = (
            loss
            + hyperparameters["scale_regularization"] * (logit_scale - np.log(10.0)).square().mean()
        )
        loss = (
            loss
            + hyperparameters["temporal_regularization"]
            * (temporal_scale - np.log(10.0)).square().mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            validation_window_scores = _multimodal_window_logits(
                video_t,
                text_t,
                modality_mask_t,
                *parameters,
            )
            validation_scores = _monotonic_permutation_scores(validation_window_scores)
            accuracy = float(
                (validation_scores[val_t].argmax(dim=1) == target_indices_t[val_t])
                .float()
                .mean()
                .item()
            )
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_state = _capture_state(parameters)
            best_epoch = epoch + 1
            stale = 0
        else:
            stale += 1
            if stale >= 20:
                break

    assert best_state is not None
    best_state["threshold"] = 0.5
    best_state["decoder"] = "monotonic_window_permutation"
    return best_state, {
        "rows": int(selected.sum()),
        "validation_rows": int(val.sum()),
        "validation_exact_accuracy": best_accuracy,
        "threshold": 0.5,
        "decoder": "monotonic_window_permutation",
        "classes": len(SEQUENCE_PERMUTATIONS),
        "temporal_windows": int(video.shape[2]),
        "best_epoch": best_epoch,
        "epochs_trained": epochs_trained,
        "modality_weights": dict(zip(features.modalities, _state_weights(best_state), strict=True)),
    }


def _sample_uniform_hyperparameters(
    *,
    points: int,
    seed: int,
) -> list[dict[str, float]]:
    """Sample reproducible points uniformly and independently within every range."""
    if points <= 0:
        raise ValueError("Hyperparameter search points must be positive")
    generator = np.random.default_rng(seed)
    return [
        {
            name: float(generator.uniform(lower, upper))
            for name, (lower, upper) in HYPERPARAMETER_RANGES.items()
        }
        for _ in range(points)
    ]


def _fit_all_categories(
    features: FeatureSet,
    validation: np.ndarray,
    *,
    epochs: int,
    hyperparameters: dict[str, float],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    heads: dict[str, dict[str, Any]] = {}
    report: dict[str, dict[str, Any]] = {}
    for category in TRAINABLE_CATEGORIES:
        if not (features.categories == category).any():
            continue
        if category == "multi":
            heads[category], report[category] = _fit_multi_category(
                features,
                validation,
                epochs=epochs,
                hyperparameters=hyperparameters,
            )
        elif category == "sequence":
            heads[category], report[category] = _fit_sequence_category(
                features,
                validation,
                epochs=epochs,
                hyperparameters=hyperparameters,
            )
        else:
            heads[category], report[category] = _fit_classification_category(
                features,
                category,
                validation,
                epochs=epochs,
                hyperparameters=hyperparameters,
            )
    return heads, report


def _aggregate_validation_accuracy(report: dict[str, dict[str, Any]]) -> tuple[float, float]:
    validation_rows = sum(int(item["validation_rows"]) for item in report.values())
    if validation_rows <= 0 or not report:
        raise ValueError("Hyperparameter search requires validation rows")
    weighted = (
        sum(
            int(item["validation_rows"]) * float(item["validation_exact_accuracy"])
            for item in report.values()
        )
        / validation_rows
    )
    macro = sum(float(item["validation_exact_accuracy"]) for item in report.values()) / len(report)
    return weighted, macro


def train_heads(
    features_path: Path,
    *,
    output: Path,
    epochs: int = DEFAULT_HEAD_EPOCHS,
    seed: int = 42,
    search_points: int = DEFAULT_SEARCH_POINTS,
) -> Path:
    import torch

    if epochs <= 0:
        raise ValueError("Epoch limit must be positive")
    features = FeatureSet.load(features_path)
    validation = subject_validation_mask(features.paths, seed=seed)
    sampled_points = _sample_uniform_hyperparameters(points=search_points, seed=seed)
    best_score = (-1.0, -1.0)
    best_trial = -1
    best_heads: dict[str, dict[str, Any]] | None = None
    best_report: dict[str, dict[str, Any]] | None = None
    history: list[dict[str, Any]] = []

    for trial, hyperparameters in enumerate(sampled_points, start=1):
        # Hold initialization and Gumbel draws constant across trials so validation
        # differences primarily reflect the sampled hyperparameters.
        torch.manual_seed(seed)
        heads, report = _fit_all_categories(
            features,
            validation,
            epochs=epochs,
            hyperparameters=hyperparameters,
        )
        weighted_accuracy, macro_accuracy = _aggregate_validation_accuracy(report)
        trial_record = {
            "trial": trial,
            "weighted_validation_accuracy": weighted_accuracy,
            "macro_validation_accuracy": macro_accuracy,
            "hyperparameters": deepcopy(hyperparameters),
        }
        history.append(trial_record)
        score = (weighted_accuracy, macro_accuracy)
        if score > best_score:
            best_score = score
            best_trial = trial
            best_heads = heads
            best_report = report
        print(
            json.dumps(
                {
                    "trial": trial,
                    "search_points": search_points,
                    "weighted_validation_accuracy": weighted_accuracy,
                    "best_weighted_validation_accuracy": best_score[0],
                }
            ),
            flush=True,
        )

    assert best_heads is not None and best_report is not None
    search = {
        "method": "uniform_random",
        "points": search_points,
        "ranges": deepcopy(HYPERPARAMETER_RANGES),
        "best_trial": best_trial,
        "best_weighted_validation_accuracy": best_score[0],
        "best_macro_validation_accuracy": best_score[1],
        "best_hyperparameters": deepcopy(sampled_points[best_trial - 1]),
        "trials": history,
    }
    checkpoint = {
        "format_version": HEAD_FORMAT_VERSION,
        "dimension": int(features.video.shape[-1]),
        "modalities": list(features.modalities),
        "default_windows": int(features.default_windows),
        "temporal_windows": int(features.temporal_windows),
        "seed": int(seed),
        "epochs": int(epochs),
        "heads": best_heads,
        "report": deepcopy(best_report),
        "search": search,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "search": {key: value for key, value in search.items() if key != "trials"},
                "categories": best_report,
            },
            indent=2,
        )
    )
    return output


def _numpy_gates(modality_mask: np.ndarray, saved: dict[str, Any]) -> np.ndarray:
    logits = saved["gate_logits"].float().numpy().copy()
    logits[~modality_mask] = -np.inf
    logits -= np.max(logits)
    gates = np.exp(logits)
    return gates / gates.sum()


def _apply_saved_head(
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
    saved: dict[str, Any],
) -> np.ndarray:
    weight = saved["weight"].float().numpy()
    scale = saved["logit_scale"].float().exp().numpy()
    bias = saved["bias"].float().numpy()
    temporal_scale = saved["temporal_scale"].float().exp().numpy()
    sim = np.einsum("mwd,od->mow", video, text)
    scaled_sim = sim * temporal_scale[:, None, None]
    max_sim = scaled_sim.max(axis=-1, keepdims=True)
    exp_sim = np.exp(scaled_sim - max_sim)
    attn = exp_sim / exp_sim.sum(axis=-1, keepdims=True)
    attended_video = np.einsum("mow,mwd->mod", attn, video)
    interaction = attended_video * text[None, :, :]
    per_modality = (interaction * weight[:, None, :]).sum(axis=-1)
    per_modality = per_modality * scale[:, None] + bias[:, None]
    return (per_modality * _numpy_gates(modality_mask, saved)[:, None]).sum(axis=0)


def _apply_saved_window_head(
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
    saved: dict[str, Any],
) -> np.ndarray:
    weight = saved["weight"].float().numpy()
    scale = saved["logit_scale"].float().exp().numpy()
    bias = saved["bias"].float().numpy()
    interaction = video[:, :, None, :] * text[None, None, :, :]
    per_modality = (interaction * weight[:, None, None, :]).sum(axis=-1)
    per_modality = per_modality * scale[:, None, None] + bias[:, None, None]
    return (per_modality * _numpy_gates(modality_mask, saved)[:, None, None]).sum(axis=0)


def _uniform_window_scores(
    video: np.ndarray,
    text: np.ndarray,
    modality_mask: np.ndarray,
) -> np.ndarray:
    per_modality = np.einsum("mwd,od->mwo", video, text)
    gates = modality_mask.astype(np.float32)
    gates /= gates.sum()
    return (per_modality * gates[:, None, None]).sum(axis=0)


def build_predictions(
    features_path: Path,
    heads_path: Path,
    *,
    output: Path,
    data_dir: str | Path | None = None,
) -> Path:
    import torch

    features = FeatureSet.load(features_path)
    checkpoint = torch.load(heads_path, map_location="cpu", weights_only=True)
    if int(checkpoint["format_version"]) != HEAD_FORMAT_VERSION:
        raise ValueError("Unsupported Stage 2 head checkpoint")
    if int(checkpoint["dimension"]) != features.video.shape[-1]:
        raise ValueError("Stage 2 head and feature dimensions do not match")
    if tuple(checkpoint["modalities"]) != features.modalities:
        raise ValueError("Stage 2 head and feature modalities do not match")
    if int(checkpoint["default_windows"]) != features.default_windows:
        raise ValueError("Stage 2 head and default feature windows do not match")
    if int(checkpoint["temporal_windows"]) != features.temporal_windows:
        raise ValueError("Stage 2 head and temporal feature windows do not match")

    heads = checkpoint["heads"]
    predictions: dict[str, str] = {}
    for index, qa_id in enumerate(features.qa_ids):
        category = str(features.categories[index])
        option_mask = features.option_mask[index]
        modality_mask = features.modality_mask[index]
        letters = tuple(
            letter for letter, present in zip("ABCD", option_mask, strict=True) if present
        )
        row_windows = int(features.window_counts[index])
        video_windows = normalize_features(features.video[index, :, :row_windows, :])
        saved = heads.get(category)

        if category == "multi":
            if not option_mask.all():
                raise ValueError("Multi decoding requires options A-D")
            candidate_text = normalize_features(features.multi_text[index])
            if saved is not None:
                if saved.get("decoder") != "fifteen_text_option_classification":
                    raise ValueError("Multi head does not use 15-option text classification")
                candidate_scores = _apply_saved_head(
                    video_windows,
                    candidate_text,
                    modality_mask,
                    saved,
                )
            else:
                candidate_window_scores = _uniform_window_scores(
                    video_windows,
                    candidate_text,
                    modality_mask,
                )
                candidate_scores = candidate_window_scores.mean(axis=0)
            predictions[str(qa_id)] = _decode_multi_combination(candidate_scores)
            continue

        if category == "sequence":
            if not option_mask.all():
                raise ValueError("Sequence decoding requires options A-D")
            text = normalize_features(features.text[index])
            if saved is not None:
                if saved.get("decoder") != "monotonic_window_permutation":
                    raise ValueError("Sequence head does not use monotonic window decoding")
                window_scores = _apply_saved_window_head(
                    video_windows,
                    text,
                    modality_mask,
                    saved,
                )
            else:
                window_scores = _uniform_window_scores(
                    video_windows,
                    text,
                    modality_mask,
                )
            candidate_scores = _numpy_monotonic_permutation_scores(window_scores)
            predictions[str(qa_id)] = _decode_sequence_candidate(candidate_scores)
            continue

        text = normalize_features(features.text[index, option_mask])
        raw_windows = _uniform_window_scores(video_windows, text, modality_mask)
        if category in GUMBEL_WINDOW_CATEGORIES:
            raw_global = relaxed_window_pool(raw_windows)
        else:
            raw_global = raw_windows.mean(axis=0)
        if saved is not None:
            if category in GUMBEL_WINDOW_CATEGORIES:
                if saved.get("temporal_pooling") != "gumbel_softmax":
                    raise ValueError(
                        f"Category {category} head does not use Gumbel-softmax pooling"
                    )
                window_scores = _apply_saved_window_head(
                    video_windows,
                    text,
                    modality_mask,
                    saved,
                )
                global_scores = relaxed_window_pool(
                    window_scores,
                    temperature=float(saved["gumbel_temperature"]),
                )
            else:
                global_scores = _apply_saved_head(
                    video_windows,
                    text,
                    modality_mask,
                    saved,
                )
            window_scores = raw_windows
        else:
            global_scores = raw_global
            window_scores = raw_windows

        predictions[str(qa_id)] = decode_option_scores(
            category,
            letters,
            global_scores,
            window_scores=window_scores,
        )

    paths = discover_dataset(data_dir)
    _, test, sample = load_tables(paths)
    output_frame = build_submission(test, sample, predictions)
    errors = validate_frame(output_frame, test, sample)
    if errors:
        raise ValueError("Generated invalid Stage 2 submission:\n" + "\n".join(errors))
    output.parent.mkdir(parents=True, exist_ok=True)
    output_frame.to_csv(output, index=False)
    print(json.dumps({"rows": len(output_frame), "output": str(output)}, indent=2))
    return output
