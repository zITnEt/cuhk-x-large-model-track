from __future__ import annotations

import argparse
import json
from pathlib import Path

from .baseline import majority_predictions, semantic_prior_predictions
from .data import PROJECT_ROOT, discover_dataset, load_tables, resolve_video_files
from .frames import extract_question_frames
from .submission import build_submission, validate_file, validate_frame


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cuhkx")
    parser.add_argument("--data-dir", help="Override CUHKX_DATA_DIR")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("info", help="Show dataset inventory and distributions")

    baseline = subparsers.add_parser("baseline", help="Create a majority-prior submission")
    baseline.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "artifacts/submissions/baseline_semantic_prior.csv",
    )
    baseline.add_argument(
        "--strategy", choices=("semantic-prior", "majority"), default="semantic-prior"
    )

    validate = subparsers.add_parser("validate-submission", help="Validate a submission CSV")
    validate.add_argument("path", type=Path)

    frames = subparsers.add_parser("extract-frames", help="Sample frames for one qa_id")
    frames.add_argument("--qa-id", required=True)
    frames.add_argument("--frames", type=int, default=8)
    frames.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "artifacts/frames"
    )
    return parser


def _info(paths, train, test, sample) -> None:
    media_paths = train["path"].tolist() + test["path"].tolist()
    resolved = sum(bool(resolve_video_files(paths, value)) for value in media_paths)
    payload = {
        "data_root": str(paths.root),
        "training_questions": len(train),
        "test_questions": len(test),
        "sample_rows": len(sample),
        "resolved_media_paths": resolved,
        "total_media_paths": len(media_paths),
        "train_by_source": train["source"].value_counts().to_dict(),
        "test_by_source": test["source"].value_counts().to_dict(),
        "train_by_category": train["category"].value_counts().to_dict(),
        "test_by_category": test["category"].value_counts().to_dict(),
    }
    print(json.dumps(payload, indent=2))


def main() -> None:
    args = _parser().parse_args()
    paths = discover_dataset(args.data_dir)
    train, test, sample = load_tables(paths)

    if args.command == "info":
        _info(paths, train, test, sample)
        return
    if args.command == "baseline":
        if args.strategy == "semantic-prior":
            predictions = semantic_prior_predictions(train, test)
        else:
            predictions = majority_predictions(train, test)
        output = build_submission(test, sample, predictions)
        errors = validate_frame(output, test, sample)
        if errors:
            raise SystemExit("Generated invalid submission:\n" + "\n".join(errors))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(args.output, index=False)
        print(f"Wrote {len(output)} rows to {args.output}")
        return
    if args.command == "validate-submission":
        errors = validate_file(args.path, test, sample)
        if errors:
            raise SystemExit("Submission is invalid:\n" + "\n".join(f"- {e}" for e in errors))
        print(f"Submission is valid: {args.path}")
        return
    if args.command == "extract-frames":
        outputs = extract_question_frames(
            args.qa_id, train, test, paths, args.output_dir, count=args.frames
        )
        print(f"Wrote {len(outputs)} frames under {args.output_dir / args.qa_id}")


if __name__ == "__main__":
    main()
