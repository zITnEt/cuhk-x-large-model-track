"""Download and verify the official UniVTG CLIP-B/32 4M checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gdown

from cuhkx.univtg import UNIVTG_GOOGLE_DRIVE_FOLDER, verify_univtg_checkpoint


def install(root: Path) -> dict[str, object]:
    root = root.resolve()
    checkpoint = root / "model_best.ckpt"
    if not checkpoint.is_file():
        root.mkdir(parents=True, exist_ok=True)
        gdown.download_folder(
            UNIVTG_GOOGLE_DRIVE_FOLDER,
            output=str(root),
            quiet=False,
            remaining_ok=True,
        )
    verification = verify_univtg_checkpoint(checkpoint)
    options = root / "opt.json"
    return {**verification, "options": str(options) if options.is_file() else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "artifacts" / "univtg-official",
    )
    print(json.dumps(install(parser.parse_args().root), indent=2))


if __name__ == "__main__":
    main()
