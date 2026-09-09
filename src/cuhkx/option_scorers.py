"""Per-category single-answer option scoring shared by the experiment branches."""
from torch import nn

SINGLE_ANSWER_SCORER = "layernorm_mlp64_v1"
DELTA_SINGLE_ANSWER_SCORER = "delta_layernorm_mlp128_v1"


def single_answer_scorer(hidden_dimension=256, dropout=0.1):
    return nn.Sequential(
        nn.LayerNorm(hidden_dimension),
        nn.Linear(hidden_dimension, 64),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(64, 1),
    )


def delta_single_answer_scorer(hidden_dimension=256, dropout=0.1):
    # The input to this scorer is concat([q_final, delta_q, q_final * delta_q])
    input_dimension = hidden_dimension * 3
    return nn.Sequential(
        nn.LayerNorm(input_dimension),
        nn.Linear(input_dimension, 128),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(128, 1),
    )
