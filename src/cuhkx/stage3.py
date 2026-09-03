from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .data import PROJECT_ROOT, discover_dataset, load_tables, resolve_video_files

DEFAULT_MODEL_ID = "OpenGVLab/InternVideo2-Chat-8B"
DEFAULT_CACHE_DIR = Path("D:/models/huggingface/hub")


def model_id() -> str:
    load_dotenv(PROJECT_ROOT / ".env")
    return os.getenv("CUHKX_STAGE3_MODEL", DEFAULT_MODEL_ID)


def build_prompt(row: Any) -> str:
    category = str(row["category"]).strip().lower()
    options = [
        f"{letter}. {str(row.get(letter, '')).strip()}"
        for letter in "ABCD"
        if str(row.get(letter, "")).strip()
    ]
    if category == "sequence":
        answer_rule = "Return only the option letters in temporal order, for example DBCA."
    elif category == "multi":
        answer_rule = "Return only all correct option letters, without spaces, for example ABD."
    else:
        answer_rule = "Return only the single correct option letter: A, B, C, or D."
    return "\n".join(
        (
            "Answer this CUHK-X video multiple-choice question using the video evidence.",
            f"Task: {row['source']} / {row['category']}",
            f"Question: {str(row['question']).strip()}",
            "Options:",
            *options,
            answer_rule,
        )
    )


def parse_answer(text: str, category: str, available: str = "ABCD") -> str:
    candidates = re.findall(r"(?<![a-zA-Z])[A-D]+(?![a-zA-Z])", text)
    if not candidates:
        candidates = re.findall(r"(?<![a-zA-Z])[a-d]+(?![a-zA-Z])", text)
        candidates = [c.upper() for c in candidates if c.lower() != "a" or len(c) > 1]
    letters = "".join(candidates)
    letters = "".join(letter for letter in letters if letter in available)
    if not letters:
        raise ValueError(f"Stage 3 did not return a valid option: {text!r}")
    if category.lower() == "sequence":
        return "".join(dict.fromkeys(letters))
    if category.lower() == "multi":
        return "".join(sorted(set(letters)))
    return letters[0]


def select_primary_video(videos: list[Path]) -> Path:
    if not videos:
        raise FileNotFoundError("No modality video is available")
    priorities = ("depth_color", "rgb", "color")
    for modality in priorities:
        for video in videos:
            if video.parent.name.lower() == modality:
                return video
    return videos[0]


def load_video(path: Path, frames: int = 8):
    import cv2
    import numpy as np
    import torch
    from torchvision.transforms import InterpolationMode, v2

    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if count <= 0:
        capture.release()
        raise ValueError(f"Could not read video frames: {path}")
    indices = np.linspace(0, count - 1, num=frames, dtype=int)
    images = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, image = capture.read()
        if not ok:
            capture.release()
            raise ValueError(f"Could not read frame {index} from {path}")
        images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    capture.release()
    tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
    transform = v2.Compose(
        [
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize(224, interpolation=InterpolationMode.BICUBIC),
            v2.CenterCrop(224),
            v2.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    return transform(tensor)


def load_model(*, four_bit: bool = False):
    import torch
    from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

    selected_model = model_id()
    kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
        "cache_dir": str(Path(os.getenv("HF_HUB_CACHE", DEFAULT_CACHE_DIR))),
    }
    if four_bit:
        kwargs["device_map"] = "auto"
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    tokenizer = AutoTokenizer.from_pretrained(
        selected_model,
        trust_remote_code=True,
        use_fast=False,
        cache_dir=kwargs["cache_dir"],
    )
    model = AutoModel.from_pretrained(selected_model, **kwargs)
    if not four_bit:
        model = model.cuda().eval()
    return model, tokenizer


def run_question(qa_id: str, *, four_bit: bool = False) -> str:
    import torch

    paths = discover_dataset()
    train, test, _ = load_tables(paths)
    rows = train.loc[train["qa_id"] == qa_id]
    if rows.empty:
        rows = test.loc[test["qa_id"] == qa_id]
    if rows.empty:
        raise ValueError(f"Unknown qa_id: {qa_id}")
    row = rows.iloc[0]
    videos = resolve_video_files(paths, row["path"])
    if not videos:
        raise FileNotFoundError(f"No video found for {qa_id}: {row['path']}")
    video = load_video(select_primary_video(videos))
    model, tokenizer = load_model(four_bit=four_bit)
    device = next(model.parameters()).device
    if device.type == "cuda":
        video = video.to(device=device, dtype=torch.bfloat16)
    response, _ = model.chat(
        tokenizer,
        "",
        build_prompt(row),
        media_type="video",
        media_tensor=video,
        chat_history=[],
        return_history=True,
        generation_config={"do_sample": False, "max_new_tokens": 16},
    )
    available = "".join(letter for letter in "ABCD" if str(row.get(letter, "")).strip())
    answer = parse_answer(response, row["category"], available)
    print(json.dumps({"qa_id": qa_id, "raw_response": response, "answer": answer}, indent=2))
    return answer


def check() -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    report: dict[str, Any] = {
        "model_id": model_id(),
        "cache_dir": str(Path(os.getenv("HF_HUB_CACHE", DEFAULT_CACHE_DIR))),
    }
    try:
        import torch
        import transformers
        from huggingface_hub import hf_hub_download

        report.update(
            {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cuda_available": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        )
        hf_hub_download(
            model_id(),
            "config.json",
            cache_dir=report["cache_dir"],
        )
        report["model_access"] = True
    except Exception as error:  # A diagnostic command should report every setup problem together.
        report["model_access"] = False
        report["error"] = str(error)
    print(json.dumps(report, indent=2))
    return 0 if report.get("model_access") and report.get("cuda_available") else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="InternVideo2 Stage 3 setup and inference")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("check", help="Check dependencies, CUDA, and gated model access")
    infer = subparsers.add_parser("infer", help="Run one CUHK-X question")
    infer.add_argument("--qa-id", required=True)
    infer.add_argument("--four-bit", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    if args.command == "check":
        raise SystemExit(check())
    run_question(args.qa_id, four_bit=args.four_bit)


if __name__ == "__main__":
    main()
