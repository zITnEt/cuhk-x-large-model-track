"""Per-category single-answer option scoring shared by the experiment branches."""
from torch import nn

SINGLE_ANSWER_SCORER = "layernorm_mlp64_v1"


def single_answer_scorer(hidden_dimension=256, dropout=0.1):
    return nn.Sequential(
        nn.LayerNorm(hidden_dimension),
        nn.Linear(hidden_dimension, 64),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(64, 1),
    )
