import torch

from cuhkx.stage2 import tokenize_complete_prompts
from cuhkx.text_prompts import TEXT_PROMPT_VERSION, option_prompts


class _Encoding(dict):
    @property
    def input_ids(self):
        return self["input_ids"]

    def __getattr__(self, name):
        return self[name]


class _Tokenizer:
    def __call__(self, prompts, *, truncation, padding=None, max_length=None,
                 return_tensors=None):
        rows = [[101, *range(len(prompt.split())), 102] for prompt in prompts]
        if return_tensors is None:
            return {"input_ids": rows}
        padded = [row + [0] * (max_length - len(row)) for row in rows]
        return _Encoding(
            input_ids=torch.tensor(padded),
            attention_mask=torch.tensor([[int(token != 0) for token in row] for row in padded]),
        )


def test_caption_v2_queries_are_complete_and_semantically_scoped():
    assert TEXT_PROMPT_VERSION == "caption_ensemble_v2"
    assert option_prompts("single", "Getting dressed") == (
        "A person is getting dressed.",
        "The video shows a person getting dressed.",
        "Someone is putting on clothes.",
    )
    first = option_prompts("combination", "Walking, Pouring")
    second = option_prompts("combination", "Pouring, Walking")
    assert first == second
    assert all("simult" not in prompt.casefold() for prompt in first)


def test_complete_prompt_tokenization_expands_past_40_and_rejects_overflow():
    tokenizer = _Tokenizer()
    prompts = [" ".join(["action"] * 44), "short action"]
    encoded = tokenize_complete_prompts(
        tokenizer, prompts, minimum_length=40, position_limit=50
    )
    assert encoded.input_ids.shape == (2, 46)
    try:
        tokenize_complete_prompts(tokenizer, prompts, minimum_length=40, position_limit=45)
    except ValueError as error:
        assert "position limit" in str(error)
    else:
        raise AssertionError("Expected overlong prompt rejection")
