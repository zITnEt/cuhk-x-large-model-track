from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, permutations
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

from .data import (
    PROJECT_ROOT,
    available_letters,
    discover_dataset,
    load_tables,
    resolve_video_files,
)

DEFAULT_MODEL_ID = "OpenGVLab/InternVideo2-Stage2_1B-224p-f4"
DEFAULT_MODEL_FILE = "InternVideo2-stage2_1b-224p-f4.pt"
DEFAULT_CACHE_DIR = Path("D:/models/huggingface/hub")
DEFAULT_UPSTREAM_REVISION = "3965eef16e2dadd0ea6c8d0cc29c8a3039df52e3"
DEFAULT_UPSTREAM_ROOT = PROJECT_ROOT / "third_party/InternVideo"
STAGE2_MODALITIES = ("Depth", "Depth_Color", "IR", "Thermal")
STAGE2_SENSOR_MODALITIES = ("IMU", "Skeleton")
STAGE2_MULTIMODAL_MODALITIES = STAGE2_MODALITIES + STAGE2_SENSOR_MODALITIES
DEFAULT_WINDOWS = 64
TEMPORAL_WINDOWS = 64
TEMPORAL_CATEGORIES = frozenset({"multi", "sequence"})
GUMBEL_WINDOW_CATEGORIES = frozenset({"single", "emotion", "object_interaction"})
SINGLE_CHOICE_CATEGORIES = frozenset({"single", "emotion", "combination", "object_interaction"})
GUMBEL_WINDOW_TEMPERATURE = 1.0
MULTI_COMBINATIONS = tuple(
    subset for size in range(1, 5) for subset in combinations(range(4), size)
)
MULTI_COMBINATION_LABELS = tuple(
    "".join("ABCD"[option] for option in subset) for subset in MULTI_COMBINATIONS
)
SEQUENCE_PERMUTATIONS = tuple(permutations(range(4)))
SEQUENCE_PERMUTATION_LABELS = tuple(
    "".join("ABCD"[option] for option in order) for order in SEQUENCE_PERMUTATIONS
)


def model_id() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    return os.getenv("CUHKX_STAGE2_MODEL", DEFAULT_MODEL_ID)


def cache_dir() -> Path:
    load_dotenv(PROJECT_ROOT / ".env")
    return Path(os.getenv("HF_HUB_CACHE", DEFAULT_CACHE_DIR)).expanduser().resolve()


def upstream_root() -> Path:
    load_dotenv(PROJECT_ROOT / ".env")
    return Path(os.getenv("CUHKX_INTERNVIDEO2_DIR", DEFAULT_UPSTREAM_ROOT)).expanduser().resolve()


def upstream_module_root() -> Path:
    return upstream_root() / "InternVideo2/multi_modality"


def windows_for_category(
    category: object,
    *,
    default_windows: int = DEFAULT_WINDOWS,
    temporal_windows: int = TEMPORAL_WINDOWS,
) -> int:
    """Return the sampling density used by a CUHK-X question category."""
    if default_windows <= 0 or temporal_windows <= 0:
        raise ValueError("window counts must be positive")
    if str(category).strip().casefold() in TEMPORAL_CATEGORIES:
        return temporal_windows
    return default_windows


def select_primary_video(videos: Sequence[Path]) -> Path:
    if not videos:
        raise FileNotFoundError("No modality video is available")
    priorities = ("depth_color", "rgb", "color")
    for modality in priorities:
        for video in videos:
            if video.parent.name.casefold() == modality:
                return video
    return videos[0]


def sample_window_indices(
    frame_count: int, *, frames: int = 4, windows: int = DEFAULT_WINDOWS
) -> np.ndarray:
    """Return deterministic frame indices for local temporal windows."""
    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    if frames <= 0 or windows <= 0:
        raise ValueError("frames and windows must be positive")

    edges = np.linspace(0, frame_count, num=windows + 1)
    sampled: list[np.ndarray] = []
    for index in range(windows):
        start = min(frame_count - 1, int(np.floor(edges[index])))
        stop = min(frame_count - 1, max(start, int(np.ceil(edges[index + 1])) - 1))
        sampled.append(np.rint(np.linspace(start, stop, num=frames)).astype(np.int64))
    return np.stack(sampled)


def relaxed_window_pool(
    window_scores: np.ndarray,
    *,
    temperature: float = GUMBEL_WINDOW_TEMPERATURE,
) -> np.ndarray:
    """Deterministically pool [window, option] scores with Gumbel-softmax weights."""
    if window_scores.ndim != 2 or window_scores.shape[0] <= 0:
        raise ValueError("Window pooling expects [window, option] scores")
    if temperature <= 0:
        raise ValueError("Gumbel-softmax temperature must be positive")
    scaled = window_scores / temperature
    scaled -= scaled.max(axis=0, keepdims=True)
    weights = np.exp(scaled)
    weights /= weights.sum(axis=0, keepdims=True)
    return (weights * window_scores).sum(axis=0)


def load_video_windows(path: Path, *, frames: int = 4, windows: int = DEFAULT_WINDOWS) -> Any:
    """Decode normalized Stage 2 inputs with shape [windows, frames, 3, 224, 224]."""
    import cv2
    import torch

    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if count <= 0:
        capture.release()
        raise ValueError(f"Could not read video frames: {path}")

    indices = sample_window_indices(count, frames=frames, windows=windows)
    decoded: dict[int, np.ndarray] = {}
    for frame_index in np.unique(indices):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, image = capture.read()
        if not ok:
            capture.release()
            raise ValueError(f"Could not read frame {frame_index} from {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (224, 224), interpolation=cv2.INTER_CUBIC)
        decoded[int(frame_index)] = image
    capture.release()

    array = np.stack([[decoded[int(item)] for item in window] for window in indices])
    array = array.astype(np.float32) / 255.0
    array = (array - np.asarray((0.485, 0.456, 0.406), dtype=np.float32)) / np.asarray(
        (0.229, 0.224, 0.225), dtype=np.float32
    )
    return torch.from_numpy(array).permute(0, 1, 4, 2, 3).contiguous()


def _clean_option(value: object) -> str:
    return " ".join(str(value).strip().rstrip(".").split())


def multi_combination_candidates(row: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Expand options A-D into the 15 non-empty combined candidate answers."""
    letters = available_letters(row)
    if letters != tuple("ABCD"):
        raise ValueError("Multi combination candidates require options A-D")
    texts = tuple(
        ", ".join(_clean_option(row["ABCD"[option]]) for option in subset)
        for subset in MULTI_COMBINATIONS
    )
    return MULTI_COMBINATION_LABELS, texts


def sequence_permutation_candidates(row: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Expand options A-D into 24 explicitly ordered action descriptions."""
    letters = available_letters(row)
    if letters != tuple("ABCD"):
        raise ValueError("Sequence permutation candidates require options A-D")
    texts = tuple(
        ", ".join(_clean_option(row["ABCD"[option]]) for option in order)
        for order in SEQUENCE_PERMUTATIONS
    )
    return SEQUENCE_PERMUTATION_LABELS, texts


def tokenize_complete_prompts(tokenizer: Any, prompts: Sequence[str], *,
                              minimum_length: int, position_limit: int) -> Any:
    """Pad complete captions; never silently drop candidate text."""
    lengths = [len(ids) for ids in tokenizer(list(prompts), truncation=False)["input_ids"]]
    needed = max(lengths, default=0)
    if needed > position_limit:
        raise ValueError(
            f"Text prompt requires {needed} tokens, exceeding the encoder's "
            f"{position_limit}-token position limit; shorten the candidate explicitly"
        )
    return tokenizer(
        list(prompts), padding="max_length", truncation=False,
        max_length=max(min(minimum_length, position_limit), needed), return_tensors="pt",
    )


def option_prompts(
    category: str,
    option: object,
    *,
    question: object | None = None,
) -> tuple[str, ...]:
    """Create a small prompt ensemble for Stage 2 video-text similarity."""
    text = _clean_option(option)
    kind = category.casefold()
    if kind == "emotion":
        prompts = (
            f"a person performing an action {text.casefold()}.",
            f"the person acts {text.casefold()}.",
            f"the manner of the action is {text.casefold()}.",
        )
    elif kind == "object_interaction":
        prompts = (
            f"a person interacting with {text}.",
            f"the person uses {text}.",
            f"the object is {text}.",
        )
    elif kind == "combination":
        actions = [item.strip() for item in text.split(",") if item.strip()]
        joined = " and ".join(actions)
        prompts = (
            f"a person performing {joined}.",
            f"the video contains the actions {joined}.",
            f"the actions are {joined}.",
        )
    elif kind == "ordered_sequence":
        actions = [item.strip() for item in text.split(",") if item.strip()]
        if len(actions) != 4:
            raise ValueError("Ordered sequence prompts require exactly four actions")
        first, second, third, fourth = actions
        prompts = (
            f"the action order is: first {first}, second {second}, "
            f"third {third}, finally {fourth}.",
            f"a person first performs {first}, then {second}, then {third}, and finally {fourth}.",
            f"the temporal sequence is {first}, followed by {second}, "
            f"followed by {third}, followed by {fourth}.",
        )
    else:
        prompts = (
            f"a person performing {text}.",
            f"the action is {text}.",
            f"a video of {text}.",
        )
    cleaned_question = _clean_option(question) if question is not None else ""
    if cleaned_question:
        prompts += (f"{cleaned_question} Candidate answer: {text}.",)
    return prompts


def single_choice_option_prompts(
    category: str,
    option: object,
    *,
    question: object,
) -> tuple[str, ...]:
    """Build question-first, candidate-specific prompts for one-answer categories."""
    kind = str(category).strip().casefold()
    if kind not in SINGLE_CHOICE_CATEGORIES:
        raise ValueError(f"Unsupported single-choice prompt category: {category!r}")
    cleaned_question = _clean_option(question)
    if not cleaned_question:
        raise ValueError("Single-choice prompt ensembles require the question text")
    text = _clean_option(option)
    category_instructions = {
        "single": (
            "Identify the single action performed by the person in the video.",
            "Decide whether the observed person performs this action.",
            "Match the person's activity to exactly one answer choice.",
        ),
        "emotion": (
            "Identify the emotion or manner expressed while the person acts.",
            "Judge how the action is performed, focusing on affect, pace, and effort.",
            "Match the observed style or manner of the action to one answer choice.",
        ),
        "combination": (
            "Identify the complete combination of actions performed in the video.",
            "Verify that every action in this candidate combination is observed.",
            "Match the full set of observed actions to one candidate combination.",
        ),
        "object_interaction": (
            "Identify the object with which the person physically interacts.",
            "Focus on the object the person touches, holds, uses, or manipulates.",
            "Distinguish the manipulated object from other objects merely visible nearby.",
        ),
    }
    labels = ("Task", "Instruction", "Focus")
    return tuple(
        f"Question: {cleaned_question}\n{label}: {instruction}\nCandidate option: {text}."
        for label, instruction in zip(labels, category_instructions[kind], strict=True)
    )


def normalize_features(values: np.ndarray, axis: int = -1) -> np.ndarray:
    norms = np.linalg.norm(values, axis=axis, keepdims=True)
    return values / np.clip(norms, 1e-12, None)


def average_prompt_embeddings(
    values: np.ndarray,
    *,
    normalize_each: bool,
) -> np.ndarray:
    """Average a prompt ensemble and return one unit-length candidate embedding."""
    embeddings = np.asarray(values, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Prompt embeddings must have shape [prompt, dimension]")
    if normalize_each:
        embeddings = normalize_features(embeddings)
    return normalize_features(embeddings.mean(axis=0, keepdims=True))[0]


@dataclass(frozen=True)
class OptionScores:
    letters: tuple[str, ...]
    global_scores: np.ndarray
    window_scores: np.ndarray


def score_embeddings(
    video_features: np.ndarray,
    text_features: np.ndarray,
    *,
    aggregate: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """Score normalized [window, dim] video and [option, dim] text features."""
    video = normalize_features(np.asarray(video_features, dtype=np.float32))
    text = normalize_features(np.asarray(text_features, dtype=np.float32))
    if video.ndim != 2 or text.ndim != 2 or video.shape[1] != text.shape[1]:
        raise ValueError("Expected compatible [window, dim] and [option, dim] features")
    window_scores = video @ text.T
    if aggregate == "mean":
        global_scores = window_scores.mean(axis=0)
    elif aggregate == "max":
        global_scores = window_scores.max(axis=0)
    else:
        raise ValueError(f"Unknown score aggregation: {aggregate}")
    return global_scores, window_scores


def decode_option_scores(
    category: str,
    letters: Sequence[str],
    global_scores: Sequence[float],
    *,
    window_scores: np.ndarray | None = None,
    multi_margin: float = 0.03,
    multi_threshold: float | None = None,
    sequence_strategy: str = "peak",
) -> str:
    """Apply CUHK-X category grammar to Stage 2 scores."""
    labels = tuple(letters)
    scores = np.asarray(global_scores, dtype=np.float32)
    if not labels or scores.shape != (len(labels),):
        raise ValueError("One score is required for every available option")

    kind = category.casefold()
    if kind == "sequence":
        if window_scores is None:
            raise ValueError("Sequence decoding requires temporal window scores")
        temporal = np.asarray(window_scores, dtype=np.float32)
        if temporal.ndim != 2 or temporal.shape[1] != len(labels):
            raise ValueError("Temporal scores must have shape [windows, options]")
        if sequence_strategy == "peak":
            positions = temporal.argmax(axis=0).astype(np.float32)
        elif sequence_strategy == "expected":
            shifted = temporal - temporal.max(axis=0, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= np.clip(probabilities.sum(axis=0, keepdims=True), 1e-12, None)
            positions = (
                probabilities * np.arange(temporal.shape[0], dtype=np.float32)[:, None]
            ).sum(axis=0)
        else:
            raise ValueError(f"Unknown sequence strategy: {sequence_strategy}")
        confidence = temporal.max(axis=0)
        order = sorted(range(len(labels)), key=lambda item: (positions[item], -confidence[item]))
        return "".join(labels[item] for item in order)

    if kind == "multi":
        if multi_threshold is None:
            cutoff = float(scores.max()) - multi_margin
            chosen = [labels[index] for index, score in enumerate(scores) if score >= cutoff]
        else:
            probabilities = 1.0 / (1.0 + np.exp(-scores))
            chosen = [
                labels[index]
                for index, probability in enumerate(probabilities)
                if probability >= multi_threshold
            ]
        if not chosen:
            chosen = [labels[int(scores.argmax())]]
        return "".join(sorted(chosen))

    return labels[int(scores.argmax())]


def _cached_checkpoint() -> Path | None:
    from huggingface_hub import try_to_load_from_cache

    candidate = try_to_load_from_cache(
        model_id(),
        DEFAULT_MODEL_FILE,
        cache_dir=str(cache_dir()),
    )
    return Path(candidate) if isinstance(candidate, str) else None


def checkpoint_path(*, local_only: bool = False) -> Path:
    cached = _cached_checkpoint()
    if cached is not None:
        return cached
    if local_only:
        raise FileNotFoundError(
            f"{DEFAULT_MODEL_FILE} is not cached. Run scripts\\download_stage2.ps1."
        )

    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            model_id(),
            DEFAULT_MODEL_FILE,
            cache_dir=str(cache_dir()),
        )
    )


def _upstream_commit() -> str | None:
    root = upstream_root()
    if not (root / ".git").exists():
        return None
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        check=False,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def check() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    report: dict[str, Any] = {
        "model_id": model_id(),
        "model_file": DEFAULT_MODEL_FILE,
        "cache_dir": str(cache_dir()),
        "upstream_root": str(upstream_root()),
        "expected_upstream_revision": DEFAULT_UPSTREAM_REVISION,
    }
    try:
        import timm
        import torch
        import transformers
        from huggingface_hub import get_hf_file_metadata, hf_hub_url

        report.update(
            {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "timm": timm.__version__,
                "cuda_available": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        )
        cached = _cached_checkpoint()
        report["checkpoint_cached"] = cached is not None
        report["checkpoint_path"] = str(cached) if cached else None
        try:
            if cached is None:
                get_hf_file_metadata(hf_hub_url(model_id(), DEFAULT_MODEL_FILE), token=True)
            report["model_access"] = True
        except Exception as error:
            report["model_access"] = False
            report["model_access_error"] = str(error)

        module_root = upstream_module_root()
        report["upstream_code_present"] = (module_root / "demo/utils.py").is_file()
        report["upstream_revision"] = _upstream_commit()
        report["upstream_revision_matches"] = report["upstream_revision"] == (
            DEFAULT_UPSTREAM_REVISION
        )
    except Exception as error:
        report["environment_error"] = str(error)

    print(json.dumps(report, indent=2))
    ready = all(
        report.get(key)
        for key in (
            "cuda_available",
            "model_access",
            "checkpoint_cached",
            "upstream_code_present",
            "upstream_revision_matches",
        )
    )
    return 0 if ready else 1


def _import_upstream() -> tuple[type[Any], type[Any], type[Any], type[Any]]:
    module_root = upstream_module_root()
    if not (module_root / "demo/utils.py").is_file():
        raise FileNotFoundError(
            "InternVideo2 source is missing. Run scripts\\prepare_internvideo2.ps1."
        )
    root_text = str(module_root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)

    from demo.utils import InternVideo2_Stage2
    from demo_config import Config
    from models.backbones.bert.xbert import BertConfig, BertForMaskedLM
    from transformers import BertTokenizer

    return InternVideo2_Stage2, Config, BertTokenizer, (BertConfig, BertForMaskedLM)


class Stage2Backend:
    """Thin Windows-compatible wrapper around the official 1B Stage 2 checkpoint."""

    def __init__(self, model: Any, tokenizer: Any, *, device: str) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self._text_cache: dict[tuple[bool, tuple[str, ...]], np.ndarray] = {}

    @classmethod
    def load(cls, *, dtype: str = "bf16", text_only: bool = False) -> Stage2Backend:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("InternVideo2 Stage 2 requires a CUDA GPU in this project")
        if dtype not in {"bf16", "fp32"}:
            raise ValueError("dtype must be 'bf16' or 'fp32'")

        resolved_checkpoint = checkpoint_path()
        upstream_class, config_class, tokenizer_class, bert_types = _import_upstream()
        bert_config_class, bert_model_class = bert_types
        module_root = upstream_module_root()
        config = config_class.from_file(str(module_root / "demo/internvideo2_stage2_config.py"))
        config = sys.modules["demo_config"].eval_dict_leaf(config)
        config.device = "cuda"
        config.compile_model = False
        config.use_bf16 = dtype == "bf16"
        config.use_half_precision = False
        config.gradient_checkpointing = False
        config.model.vision_encoder.pretrained = None
        config.model.vision_encoder.use_checkpoint = False
        config.model.vision_encoder.use_flash_attn = False
        config.model.vision_encoder.use_fused_rmsnorm = False
        config.model.vision_encoder.use_fused_mlp = False
        config.model.text_encoder.config = str(module_root / "configs/config_bert_large.json")

        tokenizer = tokenizer_class.from_pretrained(
            config.model.text_encoder.pretrained,
            cache_dir=str(cache_dir()),
        )

        class CuhkxInternVideo2Stage2(upstream_class):
            def build_text_encoder(self) -> Any:
                bert_config = bert_config_class.from_json_file(
                    self.config.model.text_encoder.config
                )
                bert_config.encoder_width = self.config.model.vision_encoder.d_model
                bert_config.gradient_checkpointing = False
                bert_config.fusion_layer = self.config.model.text_encoder.fusion_layer
                return bert_model_class(bert_config)

        class CuhkxTextOnlyStage2(torch.nn.Module):
            """Checkpoint-compatible text tower used when every video is already cached."""

            def __init__(self) -> None:
                super().__init__()
                bert_config = bert_config_class.from_json_file(config.model.text_encoder.config)
                bert_config.encoder_width = config.model.vision_encoder.d_model
                bert_config.gradient_checkpointing = False
                bert_config.fusion_layer = config.model.text_encoder.fusion_layer
                self.text_encoder = bert_model_class(bert_config)
                self.text_proj = torch.nn.Linear(
                    config.model.text_encoder.d_model,
                    config.model.embed_dim,
                )
                self.config = config
                self.tokenizer = tokenizer

            def get_text_encoder(self) -> Any:
                encoder = self.text_encoder
                return encoder.bert if hasattr(encoder, "bert") else encoder

            def get_txt_feat(self, text: str) -> Any:
                encoded = self.tokenizer(
                    text,
                    padding="max_length",
                    truncation=True,
                    max_length=self.config.max_txt_l,
                    return_tensors="pt",
                ).to(self.config.device)
                output = self.get_text_encoder()(
                    encoded.input_ids,
                    attention_mask=encoded.attention_mask,
                    return_dict=True,
                    mode="text",
                )
                feature = self.text_proj(output.last_hidden_state[:, 0])
                return feature / feature.norm(dim=-1, keepdim=True)

        model = (
            CuhkxTextOnlyStage2()
            if text_only
            else CuhkxInternVideo2Stage2(config=config, tokenizer=tokenizer, is_pretrain=True)
        )
        with torch.serialization.safe_globals([set]):
            raw = torch.load(
                resolved_checkpoint,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        if isinstance(raw, dict) and "model" in raw:
            state_dict = raw["model"]
        elif isinstance(raw, dict) and "module" in raw:
            state_dict = raw["module"]
        else:
            state_dict = raw
        if not isinstance(state_dict, dict):
            raise ValueError("The Stage 2 checkpoint does not contain a state dictionary")
        if state_dict and all(str(key).startswith("module.") for key in state_dict):
            state_dict = {str(key)[7:]: value for key, value in state_dict.items()}
        if text_only:
            state_dict = {
                str(key): value
                for key, value in state_dict.items()
                if str(key).startswith(("text_encoder.", "text_proj."))
            }

        load_result = model.load_state_dict(state_dict, strict=False)
        loaded = len(model.state_dict()) - len(load_result.missing_keys)
        if loaded < 100:
            raise RuntimeError(
                "The Stage 2 checkpoint was incompatible with the pinned official model code"
            )

        torch.backends.cuda.matmul.allow_tf32 = True
        model = model.eval()
        if dtype == "bf16":
            model = model.to(device="cuda", dtype=torch.bfloat16)
        else:
            model = model.to("cuda")
        return cls(model, tokenizer, device="cuda")

    def encode_video(self, path: Path, *, windows: int = DEFAULT_WINDOWS) -> np.ndarray:
        import torch

        if not hasattr(self.model, "vision_encoder"):
            raise RuntimeError("The text-only Stage 2 backend cannot encode uncached videos")
        inputs = load_video_windows(path, frames=4, windows=windows)
        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            # A four-clip batch is the best throughput/memory trade-off for the
            # 8 GB laptop GPU used by the local extraction workflow.
            for batch in inputs.split(4):
                features = self.model.get_vid_feat(batch.to(self.device))
                outputs.append(features.float().cpu().numpy())
        return normalize_features(np.concatenate(outputs, axis=0))

    def encode_prompts(
        self,
        prompts: Sequence[str],
        *,
        normalize_each: bool = False,
    ) -> np.ndarray:
        key = (normalize_each, tuple(prompts))
        if key in self._text_cache:
            return self._text_cache[key].copy()
        outputs = self._encode_text_batch(key[1])
        ensemble = average_prompt_embeddings(
            outputs,
            normalize_each=normalize_each,
        )
        self._text_cache[key] = ensemble
        return ensemble.copy()

    def _encode_text_batch(self, prompts: Sequence[str]) -> np.ndarray:
        """Run equivalent InternVideo2 text-tower inference for a small prompt batch."""
        import torch

        if not prompts:
            raise ValueError("At least one text prompt is required")
        with torch.inference_mode():
            encoded = tokenize_complete_prompts(
                self.tokenizer,
                prompts,
                minimum_length=self.model.config.max_txt_l,
                position_limit=self.model.get_text_encoder().config.max_position_embeddings,
            ).to(self.device)
            output = self.model.get_text_encoder()(
                encoded.input_ids,
                attention_mask=encoded.attention_mask,
                return_dict=True,
                mode="text",
            )
            features = self.model.text_proj(output.last_hidden_state[:, 0])
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return features.float().cpu().numpy()

    def encode_prompt_groups(
        self,
        prompt_groups: Sequence[Sequence[str]],
        *,
        normalize_each: bool,
    ) -> list[np.ndarray]:
        """Encode all candidate prompt groups in one text-tower batch."""
        groups = [tuple(group) for group in prompt_groups]
        flattened = tuple(prompt for group in groups for prompt in group)
        encoded = self._encode_text_batch(flattened)
        outputs: list[np.ndarray] = []
        offset = 0
        for group in groups:
            end = offset + len(group)
            ensemble = average_prompt_embeddings(
                encoded[offset:end],
                normalize_each=normalize_each,
            )
            self._text_cache[(normalize_each, group)] = ensemble
            outputs.append(ensemble.copy())
            offset = end
        return outputs

    def encode_options(self, row: Any) -> tuple[tuple[str, ...], np.ndarray]:
        letters = available_letters(row)
        category = str(row["category"]).strip().casefold()
        if category in SINGLE_CHOICE_CATEGORIES:
            features = self.encode_prompt_groups(
                [
                    single_choice_option_prompts(
                        category, row[item], question=row.get("question", "")
                    )
                    for item in letters
                ],
                normalize_each=True,
            )
        else:
            # Multi and sequence deliberately retain their existing prompt and
            # averaging paths until their dedicated decoders are revisited.
            features = [
                self.encode_prompts(
                    option_prompts(
                        category,
                        row[item],
                        question=row.get("question", ""),
                    )
                )
                for item in letters
            ]
        return letters, np.stack(features)

    def encode_multi_combinations(self, row: Any) -> tuple[tuple[str, ...], np.ndarray]:
        labels, candidates = multi_combination_candidates(row)
        features = [
            self.encode_prompts(
                option_prompts(
                    "combination",
                    candidate,
                    question=row.get("question", ""),
                )
            )
            for candidate in candidates
        ]
        return labels, np.stack(features)

    def encode_sequence_permutations(self, row: Any) -> tuple[tuple[str, ...], np.ndarray]:
        labels, candidates = sequence_permutation_candidates(row)
        features = [
            self.encode_prompts(
                option_prompts(
                    "ordered_sequence",
                    candidate,
                    question=row.get("question", ""),
                )
            )
            for candidate in candidates
        ]
        return labels, np.stack(features)

    def score_row(
        self,
        row: Any,
        path: Path,
        *,
        windows: int = DEFAULT_WINDOWS,
        aggregate: str = "mean",
    ) -> tuple[OptionScores, np.ndarray, np.ndarray]:
        video_features = self.encode_video(path, windows=windows)
        letters, text_features = self.encode_options(row)
        global_scores, window_scores = score_embeddings(
            video_features, text_features, aggregate=aggregate
        )
        category = str(row["category"]).strip().casefold()
        if category == "multi":
            global_scores = window_scores.max(axis=0)
        elif category in GUMBEL_WINDOW_CATEGORIES:
            global_scores = relaxed_window_pool(window_scores)
        return OptionScores(letters, global_scores, window_scores), video_features, text_features


def find_row(qa_id: str, train: Any, test: Any) -> Any:
    rows = train.loc[train["qa_id"] == qa_id]
    if rows.empty:
        rows = test.loc[test["qa_id"] == qa_id]
    if rows.empty:
        raise ValueError(f"Unknown qa_id: {qa_id}")
    return rows.iloc[0]


def infer_question(
    qa_id: str,
    *,
    windows: int | None = None,
    aggregate: str = "mean",
    multi_margin: float = 0.03,
    dtype: str = "bf16",
    data_dir: str | Path | None = None,
) -> str:
    paths = discover_dataset(data_dir)
    train, test, _ = load_tables(paths)
    row = find_row(qa_id, train, test)
    videos = resolve_video_files(paths, row["path"])
    path = select_primary_video(videos)
    selected_windows = windows if windows is not None else windows_for_category(row["category"])
    backend = Stage2Backend.load(dtype=dtype)
    scores, _, _ = backend.score_row(
        row,
        path,
        windows=selected_windows,
        aggregate=aggregate,
    )
    if str(row["category"]).strip().casefold() == "multi":
        answer = scores.letters[int(scores.global_scores.argmax())]
    else:
        answer = decode_option_scores(
            row["category"],
            scores.letters,
            scores.global_scores,
            window_scores=scores.window_scores,
            multi_margin=multi_margin,
        )
    payload = {
        "qa_id": qa_id,
        "video": str(path),
        "windows": selected_windows,
        "letters": scores.letters,
        "global_scores": scores.global_scores.tolist(),
        "window_scores": scores.window_scores.tolist(),
        "answer": answer,
    }
    print(json.dumps(payload, indent=2))
    return answer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="InternVideo2 Stage 2 CUHK-X pipeline")
    parser.add_argument("--data-dir", help="Override CUHKX_DATA_DIR")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check", help="Check CUDA, model access, weights, and upstream code")

    infer = subparsers.add_parser("infer", help="Score and decode one CUHK-X question")
    infer.add_argument("--qa-id", required=True)
    infer.add_argument(
        "--windows",
        type=int,
        help="Override the universal 64-window default",
    )
    infer.add_argument("--aggregate", choices=("mean", "max"), default="mean")
    infer.add_argument("--multi-margin", type=float, default=0.03)
    infer.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")

    features = subparsers.add_parser("features", help="Cache train or test Stage 2 features")
    features.add_argument("--split", choices=("train", "test"), required=True)
    features.add_argument("--windows", type=int, default=DEFAULT_WINDOWS)
    features.add_argument("--temporal-windows", type=int, default=TEMPORAL_WINDOWS)
    features.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    features.add_argument("--output", type=Path)

    train_head = subparsers.add_parser("train-head", help="Train lightweight CUHK-X heads")
    train_head.add_argument("--features", type=Path, required=True)
    train_head.add_argument("--output", type=Path)
    train_head.add_argument("--epochs", type=int, default=200)
    train_head.add_argument("--search-points", type=int, default=50)
    train_head.add_argument("--trial", type=int)
    train_head.add_argument("--sequence-decoder", choices=("drop_dtw", "ctc"), default="drop_dtw")
    train_head.add_argument(
        "--multi-calibration-subjects", nargs="+", default=[], metavar="SUBJECT",
        help="Reserve entire training subjects for two-temperature calibration (folds=1)",
    )
    train_head.add_argument("--folds", type=int, default=1)
    train_head.add_argument("--seed", type=int, default=42)

    predict = subparsers.add_parser("predict", help="Build a submission from cached features")
    predict.add_argument("--features", type=Path, required=True)
    predict.add_argument("--head", type=Path, required=True)
    predict.add_argument("--output", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "check":
        raise SystemExit(check())
    if args.command == "infer":
        infer_question(
            args.qa_id,
            windows=args.windows,
            aggregate=args.aggregate,
            multi_margin=args.multi_margin,
            dtype=args.dtype,
            data_dir=args.data_dir,
        )
        return

    from .stage2_head import build_predictions, extract_features, train_heads

    if args.command == "features":
        default = PROJECT_ROOT / f"artifacts/features/stage2_{args.split}.npz"
        extract_features(
            args.split,
            output=args.output or default,
            windows=args.windows,
            temporal_windows=args.temporal_windows,
            dtype=args.dtype,
            data_dir=args.data_dir,
        )
        return
    if args.command == "train-head":
        default_name = "stage2_heads_cv.pt" if args.folds > 1 else "stage2_heads.pt"
        default = PROJECT_ROOT / f"artifacts/models/{default_name}"
        train_heads(
            args.features,
            output=args.output or default,
            epochs=args.epochs,
            seed=args.seed,
            search_points=args.search_points,
            folds=args.folds,
            selected_trial=args.trial,
            sequence_decoder=args.sequence_decoder,
            multi_calibration_subjects=tuple(args.multi_calibration_subjects),
        )
        return
    default = PROJECT_ROOT / "artifacts/submissions/stage2.csv"
    build_predictions(
        args.features,
        args.head,
        output=args.output or default,
        data_dir=args.data_dir,
    )


if __name__ == "__main__":
    main()
