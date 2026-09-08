from pathlib import Path

import pandas as pd
import pytest

from cuhkx.stage3 import build_prompt, parse_answer, select_primary_video


def _row(category: str = "single") -> pd.Series:
    return pd.Series(
        {
            "source": "HAU",
            "category": category,
            "question": "Which action is performed?",
            "A": "Walking",
            "B": "Squats",
            "C": "",
            "D": "",
        }
    )


def test_prompt_contains_task_question_options_and_exact_output_rule() -> None:
    prompt = build_prompt(_row())
    assert "HAU / single" in prompt
    assert "A. Walking" in prompt
    assert "B. Squats" in prompt
    assert "C." not in prompt
    assert "single correct option letter" in prompt


def test_parse_answer_respects_category_grammar() -> None:
    assert parse_answer("The answer is B.", "single", "AB") == "B"
    assert parse_answer("D, A and B", "multi") == "ABD"
    assert parse_answer("DBCA", "sequence") == "DBCA"


def test_parse_answer_rejects_missing_or_unavailable_letters() -> None:
    with pytest.raises(ValueError):
        parse_answer("I do not know", "single")
    with pytest.raises(ValueError):
        parse_answer("Option D", "single", "ABC")


def test_depth_color_is_selected_as_the_primary_video() -> None:
    videos = [Path("clip/Depth/Depth.mp4"), Path("clip/Depth_Color/Depth_Color.mp4")]
    assert select_primary_video(videos) == videos[1]
