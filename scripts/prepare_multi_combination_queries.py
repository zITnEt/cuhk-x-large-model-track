"""Add 15 Combination query embeddings while streaming the existing feature archive."""
from __future__ import annotations

import argparse
import io
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cuhkx.stage2 import MULTI_COMBINATION_LABELS, Stage2Backend


def upgrade(features, questions, output, backend):
    if output.exists() or features.resolve() == output.resolve():
        raise ValueError("Choose a new output archive; existing files are never overwritten")
    rows = pd.read_csv(questions, dtype=str, keep_default_na=False)
    if rows.qa_id.duplicated().any():
        raise ValueError("Question IDs must be unique")
    rows = rows.set_index("qa_id")
    with np.load(features, allow_pickle=False) as archive:
        ids, categories = archive["qa_ids"], archive["categories"]
        width = archive["text"].shape[-1]
    embeddings = np.zeros((len(ids), 15, width), dtype=np.float16)
    multi_indices = np.flatnonzero(categories == "multi")
    print(f"Encoding {len(multi_indices)} Multi questions, 15 set queries each", flush=True)
    for completed, index in enumerate(multi_indices, 1):
        row = rows.loc[str(ids[index])]
        if row["category"].strip().casefold() != "multi":
            raise ValueError(f"Category mismatch for {ids[index]}")
        labels, encoded = backend.encode_multi_combinations(row)
        if tuple(labels) != MULTI_COMBINATION_LABELS or encoded.shape != (15, width):
            raise ValueError("Invalid Combination query ordering or dimensions")
        if not np.isfinite(encoded).all() or np.any(np.linalg.norm(encoded, axis=-1) == 0):
            raise ValueError("Invalid text embeddings")
        embeddings[index] = encoded
        if completed % 25 == 0 or completed == len(multi_indices):
            print(f"Encoded {completed}/{len(multi_indices)} Multi questions", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    if temporary.exists():
        raise ValueError(f"Partial archive already exists: {temporary}")
    print(f"Writing feature archive: {output}", flush=True)
    with zipfile.ZipFile(features) as source, zipfile.ZipFile(
        temporary, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True,
    ) as destination:
        for member in source.infolist():
            if member.filename in ("multi_text.npy", "multi_query_format.npy"):
                continue
            print(f"Copying {member.filename}", flush=True)
            with source.open(member) as src, destination.open(member.filename, "w", force_zip64=True) as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        for name, value in {
            "multi_text": embeddings,
            "multi_query_format": np.asarray("combination_question_first_full_v1"),
        }.items():
            buffer = io.BytesIO()
            np.save(buffer, value, allow_pickle=False)
            destination.writestr(name + ".npy", buffer.getvalue())
    temporary.replace(output)
    print(f"Wrote {output}: {int((categories == 'multi').sum())} Multi rows x 15 queries", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    upgrade(args.features, args.questions, args.output, Stage2Backend.load(text_only=True))


if __name__ == "__main__":
    main()
