"""Caption ensembles for the frozen InternVideo2 Stage 2 text tower.

Keep labels semantically faithful: no inferred props, motives, or simultaneity.
The question is deliberately excluded: CUHK-X questions repeat category metadata.
"""

TEXT_PROMPT_VERSION = "caption_ensemble_v2"

_ACTION_FIXES = {
    "jumping jacks": "doing jumping jacks",
    "lunges": "doing lunges",
    "squats": "doing squats",
    "brushing teeth": "brushing their teeth",
    "combing hair": "combing their hair",
    "washing face": "washing their face",
    "wiping hands": "wiping their hands",
    "wiping surface": "wiping a surface",
    "massaging oneself": "massaging themselves",
    "checking body temperature": "checking their body temperature",
    "listening to the music with headphones": "listening to music with headphones",
}

_ACTION_PARAPHRASES = {
    "getting dressed": "putting on clothes",
    "undressing": "taking off clothes",
    "checking the time": "looking at the time",
    "grabbing utensils": "picking up utensils",
    "using a phone": "using a mobile phone",
    "watching tv": "watching television",
    "taking a selfie": "taking a photo of themselves",
    "turning a page": "turning over a page",
}

_MANNER_FIXES = {
    "hasitly": "hastily",
    "serioiusly": "seriously",
    "tensly": "tensely",
    "contently": "contentedly",
    "orderly": "in an orderly manner",
}


def _clean(value: object) -> str:
    text = " ".join(str(value).strip().rstrip(".").split()).casefold()
    if not text or text in {"nan", "none"}:
        raise ValueError("A text candidate must not be empty")
    return text


def _action(value: object) -> str:
    text = _clean(value)
    return _ACTION_FIXES.get(text, text)


def option_prompts(
    category: str, option: object, *, question: object | None = None,
) -> tuple[str, ...]:
    """Return three complete captions with equal weight, without QA boilerplate."""
    kind = str(category).strip().casefold()
    text = _clean(option)
    if kind == "emotion":
        manner = _MANNER_FIXES.get(text, text)
        return (
            f"A person is acting {manner}.",
            f"A person performs an action {manner}.",
            f"The person moves {manner}.",
        )
    if kind == "object_interaction":
        obj = {
            "a clothes": "clothes",
            "a documents": "documents",
            "a headphones": "headphones",
        }.get(text, text)
        return (
            f"A person is interacting with {obj}.",
            f"A person interacts physically with {obj}.",
            f"The person is in physical contact with {obj}.",
        )
    if kind in {"combination", "ordered_sequence"}:
        actions = [_action(item) for item in text.split(",")]
        if kind == "ordered_sequence":
            if len(actions) != 4:
                raise ValueError("Ordered sequence prompts require exactly four actions")
            a, b, c, d = actions
            return (
                f"A person is first {a}, then {b}, then {c}, and finally {d}.",
                f"First the person is {a}; next {b}; next {c}; finally {d}.",
                f"The person goes from {a} to {b}, then to {c}, and finally to {d}.",
            )
        actions = sorted(set(actions))
        joined = (
            ", ".join(actions[:-1]) + " and " + actions[-1]
            if len(actions) > 1 else actions[0]
        )
        return (
            f"A person is {joined}.",
            f"The person's activities include {joined}.",
            f"The video shows a person {joined}.",
        )
    if kind not in {"single", "multi", "sequence"}:
        raise ValueError(f"Unsupported prompt category: {category!r}")
    action = _action(text)
    alternate = _ACTION_PARAPHRASES.get(text, action)
    return (
        f"A person is {action}.",
        f"The video shows a person {action}.",
        f"Someone is {alternate}.",
    )


def single_choice_option_prompts(
    category: str, option: object, *, question: object,
) -> tuple[str, ...]:
    """Compatibility entry point for the four single-answer categories."""
    if str(category).strip().casefold() not in {
        "single", "emotion", "combination", "object_interaction",
    }:
        raise ValueError(f"Unsupported single-choice prompt category: {category!r}")
    return option_prompts(category, option, question=question)
