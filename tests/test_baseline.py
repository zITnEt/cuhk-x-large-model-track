import pandas as pd

from cuhkx.baseline import majority_predictions, semantic_prior_predictions


def test_majority_predictions_are_conditioned_by_source_and_category() -> None:
    train = pd.DataFrame(
        [
            {"source": "HAU", "category": "single", "answer": "B"},
            {"source": "HAU", "category": "single", "answer": "B"},
            {"source": "HAU", "category": "single", "answer": "A"},
            {"source": "HARn", "category": "single", "answer": "C"},
            {"source": "HARn", "category": "single", "answer": "C"},
        ]
    )
    test = pd.DataFrame(
        [
            {
                "qa_id": "t1",
                "source": "HAU",
                "category": "single",
                "A": "a",
                "B": "b",
                "C": "c",
                "D": "d",
            },
            {
                "qa_id": "t2",
                "source": "HARn",
                "category": "single",
                "A": "a",
                "B": "b",
                "C": "c",
                "D": "d",
            },
        ]
    )
    assert majority_predictions(train, test) == {"t1": "B", "t2": "C"}


def test_semantic_prior_learns_correct_option_text() -> None:
    train = pd.DataFrame(
        [
            {
                "source": "HAU",
                "category": "single",
                "question": "Which action?",
                "A": "Jumping",
                "B": "Sitting",
                "C": "",
                "D": "",
                "answer": "A",
            },
            {
                "source": "HAU",
                "category": "single",
                "question": "Which action?",
                "A": "Sitting",
                "B": "Jumping",
                "C": "",
                "D": "",
                "answer": "B",
            },
        ]
    )
    test = pd.DataFrame(
        [
            {
                "qa_id": "t1",
                "source": "HAU",
                "category": "single",
                "question": "Which action?",
                "A": "Sitting",
                "B": "Jumping",
                "C": "",
                "D": "",
            }
        ]
    )
    assert semantic_prior_predictions(train, test) == {"t1": "B"}
