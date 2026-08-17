from __future__ import annotations

from collections import Counter

import pandas as pd

from .data import available_letters
from .submission import normalize_answer


def _winner(values: pd.Series) -> str:
    counts = Counter(str(value).strip().upper() for value in values if str(value).strip())
    return counts.most_common(1)[0][0] if counts else ""


def majority_predictions(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, str]:
    """Category/source-conditioned answer prior for an end-to-end plumbing check."""
    working = train.copy()
    working["answer"] = [
        normalize_answer(answer, category)
        for answer, category in zip(working["answer"], working["category"], strict=True)
    ]

    by_source_category = working.groupby(["source", "category"])["answer"].agg(_winner)
    by_category = working.groupby("category")["answer"].agg(_winner)
    by_source = working.groupby("source")["answer"].agg(_winner)
    global_answer = _winner(working["answer"])

    predictions: dict[str, str] = {}
    for _, row in test.iterrows():
        source = row["source"]
        category = row["category"]
        answer = by_source_category.get(
            (source, category), by_category.get(category, by_source.get(source, global_answer))
        )
        answer = normalize_answer(answer, category)
        allowed = set(available_letters(row))
        if not answer or not set(answer).issubset(allowed):
            answer = next(iter(available_letters(row)), "A")
        predictions[row["qa_id"]] = answer
    return predictions


def _text(value: object) -> str:
    return " ".join(str(value).casefold().split())


def semantic_prior_predictions(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, str]:
    """Estimate whether an option text is correct from its training-set history.

    This is still video-blind, but it is a more useful sanity baseline than a raw
    answer-letter prior because question templates and action labels repeat.
    """
    fallback = majority_predictions(train, test)
    counts: dict[tuple[str, str, str, str], list[int]] = {}

    for _, row in train.iterrows():
        category = str(row["category"])
        correct = set(normalize_answer(row["answer"], category))
        for letter in available_letters(row):
            option = _text(row[letter])
            keys = (
                (str(row["source"]), category, _text(row["question"]), option),
                (str(row["source"]), category, "", option),
                ("", category, "", option),
            )
            for key in keys:
                totals = counts.setdefault(key, [0, 0])
                totals[0] += 1
                totals[1] += int(letter in correct)

    predictions: dict[str, str] = {}
    for _, row in test.iterrows():
        qa_id = str(row["qa_id"])
        category = str(row["category"])
        if category == "sequence":
            predictions[qa_id] = fallback[qa_id]
            continue

        scored: list[tuple[str, float, int]] = []
        for letter in available_letters(row):
            option = _text(row[letter])
            keys = (
                (str(row["source"]), category, _text(row["question"]), option),
                (str(row["source"]), category, "", option),
                ("", category, "", option),
            )
            evidence = next((counts[key] for key in keys if key in counts), None)
            if evidence:
                total, correct = evidence
                scored.append((letter, (correct + 1) / (total + 2), total))

        if not scored:
            predictions[qa_id] = fallback[qa_id]
        elif category == "multi":
            chosen = [letter for letter, score, _ in scored if score >= 0.5]
            if not chosen:
                chosen = [max(scored, key=lambda item: (item[1], item[2]))[0]]
            predictions[qa_id] = "".join(sorted(chosen))
        else:
            predictions[qa_id] = max(scored, key=lambda item: (item[1], item[2]))[0]
    return predictions
