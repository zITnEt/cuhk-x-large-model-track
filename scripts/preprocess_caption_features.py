"""Replace only text embeddings in existing multimodal feature archives."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

from cuhkx.stage2 import Stage2Backend, checkpoint_path, model_id
from cuhkx.text_prompts import TEXT_PROMPT_VERSION, option_prompts


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replace_text(source, output, text, metadata):
    """Copy an archive byte-for-byte except for text and prompt provenance."""
    if output.exists() or source.resolve() == output.resolve():
        raise FileExistsError(output)
    replacements = {"text": text, **{key: np.asarray(value) for key, value in metadata.items()}}
    temporary = output.with_suffix(".partial.npz")
    with (
        zipfile.ZipFile(source) as old,
        zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True,
        ) as new,
    ):
        for item in old.infolist():
            if item.filename.removesuffix(".npy") in replacements:
                continue
            with old.open(item) as reader, new.open(item.filename, "w", force_zip64=True) as writer:
                shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)
        for key, value in replacements.items():
            buffer = io.BytesIO()
            np.save(buffer, value, allow_pickle=False)
            new.writestr(key + ".npy", buffer.getvalue())
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(temporary) as new:
        for item in old.infolist():
            if item.filename.removesuffix(".npy") not in replacements:
                copied = new.getinfo(item.filename)
                assert (copied.CRC, copied.file_size) == (item.CRC, item.file_size)
        assert new.testzip() is None
    with np.load(temporary, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["text"], text)
        assert archive["text_prompt_version"].item() == TEXT_PROMPT_VERSION
    temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-source", type=Path, required=True)
    parser.add_argument("--test-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = []
    unique = {}
    for split, source, folder, filename in (
        ("train", args.train_source, "Training", "training_qa.csv"),
        ("test", args.test_source, "Testing", "test_qa.csv"),
    ):
        with (args.data_dir / folder / filename).open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        by_id = {row["qa_id"]: row for row in rows}
        assert len(by_id) == len(rows)
        with np.load(source, allow_pickle=False) as archive:
            assert archive["model_id"].item() == model_id()
            ids = archive["qa_ids"]
            paths = archive["paths"]
            categories = archive["categories"]
            masks = archive["option_mask"].astype(bool)
            shape = archive["text"].shape
            assert len(ids) == len(set(ids.tolist())) == len(rows)
            assert set(ids.tolist()) == set(by_id)
        groups = []
        for row_index, qa_id in enumerate(ids):
            row = by_id[str(qa_id)]
            assert row["category"] == categories[row_index] and row["path"] == paths[row_index]
            for option_index, letter in enumerate("ABCD"):
                assert bool(row[letter].strip()) == bool(masks[row_index, option_index])
                if not masks[row_index, option_index]:
                    continue
                group = option_prompts(
                    row["category"], row[letter], question=row["question"]
                )
                unique.setdefault(group, len(unique))
                groups.append((row_index, option_index, group))
        inputs.append((split, source, ids, masks, shape, groups))

    prompt_groups = list(unique)
    provenance = {
        "text_prompt_version": TEXT_PROMPT_VERSION,
        "text_token_policy": "complete_to_position_limit",
        "text_checkpoint_sha256": digest(checkpoint_path()),
        "text_prompt_code_sha256": digest(
            Path(__file__).resolve().parents[1] / "src/cuhkx/text_prompts.py"
        ),
        "text_dtype": "bf16_projection_fp32_normalization_fp16_storage",
    }
    signature = hashlib.sha256(
        json.dumps([provenance, prompt_groups], sort_keys=True).encode()
    ).hexdigest()
    cache = args.output_dir / f"text_embeddings_{signature[:16]}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as archive:
            assert archive["signature"].item() == signature
            embeddings = archive["embeddings"]
    else:
        backend = Stage2Backend.load(text_only=True)
        embeddings = np.stack(
            backend.encode_prompt_groups(prompt_groups, normalize_each=True)
        ).astype(np.float32)
        np.savez_compressed(cache, signature=np.asarray(signature), embeddings=embeddings)
        del backend
    assert embeddings.shape == (len(prompt_groups), 512) and np.isfinite(embeddings).all()
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5)

    report = {"provenance": provenance, "unique_ensembles": len(prompt_groups), "outputs": []}
    for split, source, ids, masks, shape, groups in inputs:
        text = np.zeros(shape, dtype=np.float16)
        for row_index, option_index, group in groups:
            text[row_index, option_index] = embeddings[unique[group]]
        assert np.isfinite(text).all() and not np.count_nonzero(text[~masks])
        np.testing.assert_allclose(
            np.linalg.norm(text[masks].astype(np.float32), axis=1), 1, atol=5e-4
        )
        output = args.output_dir / f"stage2_{split}_hierarchical_aux12_caption_v2.npz"
        source_hash = digest(source)
        replace_text(
            source, output, text, {**provenance, "text_source_archive_sha256": source_hash}
        )
        entry = {
            "split": split,
            "source": str(source.resolve()),
            "source_sha256": source_hash,
            "output": str(output.resolve()),
            "output_sha256": digest(output),
            "rows": len(ids),
            "valid_options": int(masks.sum()),
            "text_shape": list(shape),
            "preserved_members_crc_verified": True,
            "archive_integrity_verified": True,
        }
        report["outputs"].append(entry)
        (args.output_dir / "preprocessing_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(json.dumps(entry), flush=True)


if __name__ == "__main__":
    main()
