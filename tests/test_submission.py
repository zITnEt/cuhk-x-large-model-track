import pandas as pd

from cuhkx.submission import build_submission, normalize_answer, validate_frame


def test_normalize_multi_sorts_and_deduplicates() -> None:
    assert normalize_answer("D, A, D, B", "multi") == "ABD"
    assert normalize_answer("dbca", "sequence") == "DBCA"


def test_build_and_validate_submission() -> None:
    test = pd.DataFrame(
        [
            {
                "qa_id": "test_0001",
                "source": "HAU",
                "path": "x",
                "category": "single",
                "question": "q",
                "A": "a",
                "B": "b",
                "C": "c",
                "D": "d",
            },
            {
                "qa_id": "test_0002",
                "source": "HARn",
                "path": "y",
                "category": "multi",
                "question": "q",
                "A": "a",
                "B": "b",
                "C": "c",
                "D": "",
            },
        ]
    )
    sample = pd.DataFrame({"qa_id": ["test_0001", "test_0002"], "answer": ["A", "A"]})
    output = build_submission(test, sample, {"test_0001": "B", "test_0002": "CA"})
    assert output["answer"].tolist() == ["B", "AC"]
    assert validate_frame(output, test, sample) == []


def test_rejects_unavailable_choice() -> None:
    test = pd.DataFrame(
        [
            {
                "qa_id": "test_0001",
                "category": "single",
                "A": "a",
                "B": "b",
                "C": "c",
                "D": "",
            }
        ]
    )
    sample = pd.DataFrame({"qa_id": ["test_0001"], "answer": ["A"]})
    submission = pd.DataFrame({"qa_id": ["test_0001"], "answer": ["D"]})
    errors = validate_frame(submission, test, sample)
    assert any("unavailable" in error for error in errors)

