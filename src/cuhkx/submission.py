from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from .data import available_letters, read_csv

SINGLE_CATEGORIES = {"single", "combination", "emotion", "object_interaction"}


def normalize_answer(value: object, category: str) -> str:
    letters = "".join(character for character in str(value).upper() if character in "ABCD")
    if category == "multi":
        return "".join(sorted(set(letters)))
    return letters


def target_column(sample: pd.DataFrame) -> str:
    candidates = [column for column in sample.columns if column != "qa_id"]
    if len(candidates) != 1:
        raise ValueError(f"Expected one submission target column, found {candidates}")
    return candidates[0]


def build_submission(
    test: pd.DataFrame,
    sample: pd.DataFrame,
    predictions: Mapping[str, str],
) -> pd.DataFrame:
    target = target_column(sample)
    output = sample[["qa_id"]].copy()
    categories = test.set_index("qa_id")["category"].to_dict()
    output[target] = [
        normalize_answer(predictions.get(qa_id, ""), categories.get(qa_id, ""))
        for qa_id in output["qa_id"]
    ]
    return output


def validate_frame(
    submission: pd.DataFrame,
    test: pd.DataFrame,
    sample: pd.DataFrame,
) -> list[str]:
    errors: list[str] = []
    expected_target = target_column(sample)

    if list(submission.columns) != ["qa_id", expected_target]:
        actual_columns = list(submission.columns)
        errors.append(
            f"Columns must be exactly ['qa_id', '{expected_target}']; got {actual_columns}"
        )
        return errors
    if submission["qa_id"].duplicated().any():
        errors.append("qa_id contains duplicates")

    expected_ids = sample["qa_id"].tolist()
    actual_ids = submission["qa_id"].tolist()
    if actual_ids != expected_ids:
        missing = sorted(set(expected_ids).difference(actual_ids))[:5]
        extra = sorted(set(actual_ids).difference(expected_ids))[:5]
        errors.append(
            f"qa_id values/order do not match the sample (missing={missing}, extra={extra})"
        )

    by_id = test.set_index("qa_id")
    for row_number, row in submission.iterrows():
        qa_id = row["qa_id"]
        if qa_id not in by_id.index:
            continue
        test_row = by_id.loc[qa_id]
        category = str(test_row["category"]).strip()
        raw_answer = str(row[expected_target]).strip().upper()
        answer = normalize_answer(raw_answer, category)
        if not raw_answer or raw_answer != answer:
            errors.append(f"row {row_number + 2} ({qa_id}): malformed answer {raw_answer!r}")
            continue

        allowed = set(available_letters(test_row))
        invalid = sorted(set(answer).difference(allowed))
        if invalid:
            errors.append(f"row {row_number + 2} ({qa_id}): unavailable choices {invalid}")
        if len(set(answer)) != len(answer):
            errors.append(f"row {row_number + 2} ({qa_id}): repeated choice letter")
        if category in SINGLE_CATEGORIES and len(answer) != 1:
            errors.append(f"row {row_number + 2} ({qa_id}): {category} requires one letter")
        if category == "sequence" and len(answer) < 2:
            errors.append(f"row {row_number + 2} ({qa_id}): sequence requires ordered letters")

        if len(errors) >= 25:
            errors.append("stopped after 25 errors")
            break
    return errors


def validate_file(path: str | Path, test: pd.DataFrame, sample: pd.DataFrame) -> list[str]:
    return validate_frame(read_csv(Path(path)), test, sample)
