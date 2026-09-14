"""Add caption-v2 Multi Combination query embeddings to a caption-v2 cache."""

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
from cuhkx.stage2 import Stage2Backend, multi_combination_candidates  # noqa: E402
from cuhkx.text_prompts import TEXT_PROMPT_VERSION, option_prompts  # noqa: E402


def _write_array(destination: zipfile.ZipFile, name: str, value: np.ndarray) -> None:
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    destination.writestr(name + ".npy", buffer.getvalue())


def upgrade(
    features: Path,
    questions: Path,
    output: Path,
    backend: Stage2Backend | None,
    query_source: Path | None = None,
) -> Path:
    if output.exists() or output.resolve() == features.resolve():
        raise ValueError("Choose a new output archive; existing files are never overwritten")
    rows = pd.read_csv(questions, dtype=str, keep_default_na=False).set_index("qa_id")
    if rows.index.duplicated().any():
        raise ValueError("Question IDs must be unique")
    with np.load(features, allow_pickle=False) as source:
        ids, categories = source["qa_ids"].astype(str), source["categories"].astype(str)
        width = int(source["text"].shape[-1])
        if str(source["text_prompt_version"].item()) != TEXT_PROMPT_VERSION:
            raise ValueError(f"Expected {TEXT_PROMPT_VERSION} option query embeddings")
    multi_indices = np.flatnonzero(categories == "multi")
    groups: list[tuple[str, ...]] = []
    assignments: list[tuple[int, int, tuple[str, ...]]] = []
    unique: dict[tuple[str, ...], int] = {}
    for index in multi_indices:
        row = rows.loc[ids[index]]
        if row["category"].casefold() != "multi":
            raise ValueError(f"Category mismatch for {ids[index]}")
        _, candidates = multi_combination_candidates(row)
        for set_index, candidate in enumerate(candidates):
            prompt_group = option_prompts("combination", candidate, question=row["question"])
            if prompt_group not in unique:
                unique[prompt_group] = len(groups)
                groups.append(prompt_group)
            assignments.append((index, set_index, prompt_group))
    if query_source is not None:
        with np.load(query_source, allow_pickle=False) as queries:
            if (
                not np.array_equal(ids, queries["qa_ids"].astype(str))
                or not np.array_equal(categories, queries["categories"].astype(str))
                or str(queries["multi_query_prompt_version"].item()) != TEXT_PROMPT_VERSION
            ):
                raise ValueError("Query source does not exactly match the target caption cache")
            multi_text = queries["multi_text"].astype(np.float16)
    else:
        if backend is None:
            raise ValueError("A text backend is required without --query-source")
        vectors = []
        for start in range(0, len(groups), 64):
            vectors.extend(backend.encode_prompt_groups(groups[start:start + 64], normalize_each=True))
            print(f"Encoded {min(start + 64, len(groups))}/{len(groups)} caption set prompts", flush=True)
        encoded = np.stack(vectors).astype(np.float32)
        if encoded.shape != (len(groups), width) or not np.isfinite(encoded).all():
            raise ValueError("Invalid caption Combination query embeddings")
        np.testing.assert_allclose(np.linalg.norm(encoded, axis=1), 1, atol=1e-5)
        multi_text = np.zeros((len(ids), 15, width), dtype=np.float16)
        for index, set_index, prompt_group in assignments:
            multi_text[index, set_index] = encoded[unique[prompt_group]]
    selected = multi_text[multi_indices].astype(np.float32)
    if np.any(np.linalg.norm(selected, axis=-1) == 0):
        raise ValueError("A Multi set query was not encoded")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".partial")
    with zipfile.ZipFile(features) as source, zipfile.ZipFile(
        temporary, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True
    ) as destination:
        for member in source.infolist():
            if member.filename in {"multi_text.npy", "multi_query_prompt_version.npy"}:
                continue
            with source.open(member) as src, destination.open(
                member.filename, "w", force_zip64=True
            ) as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        _write_array(destination, "multi_text", multi_text)
        _write_array(destination, "multi_query_prompt_version", np.asarray(TEXT_PROMPT_VERSION))
    temporary.replace(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--query-source",
        type=Path,
        help="Validated cache from which to reuse exact caption Multi query embeddings.",
    )
    args = parser.parse_args()
    backend = None if args.query_source else Stage2Backend.load(text_only=True)
    print(upgrade(args.features, args.questions, args.output, backend, args.query_source))


if __name__ == "__main__":
    main()
