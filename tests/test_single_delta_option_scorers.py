import torch
import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

from cuhkx.hierarchical_head import SharedCategoryMISTHead
from cuhkx.option_scorers import DELTA_SINGLE_ANSWER_SCORER

def create_model():
    return SharedCategoryMISTHead(
        512, 6,
        visual_fusion_mode="hierarchical_native",
        hidden_dimension=256,
        heads=4,
        iterations=2,
        dropout=0.1,
        temporal_encoder_layers=0,
        sensor_modalities=2,
        single_choice_scorer=DELTA_SINGLE_ANSWER_SCORER
    )

def test_shape_and_math():
    model = create_model()
    B = 2
    video = torch.randn(B, 6, 64, 512)
    vjepa = torch.randn(B, 4, 32, 1024)
    text = torch.randn(B, 4, 512)
    mask = torch.ones(B, 6, dtype=torch.bool)
    
    initial, query, _ = model._encode(video, text, mask, vjepa_video=vjepa, category="single")
    
    assert initial.shape == (B, 4, 256)
    assert query.shape == (B, 4, 256)
    
    # Mathematical tests
    model.eval()
    with torch.no_grad():
        initial, query, _ = model._encode(video, text, mask, vjepa_video=vjepa, category="single")
        
        q_initial_norm = model.final_norm(initial)
        delta_q = query - q_initial_norm
        expected_scorer_features = torch.cat([query, delta_q, query * delta_q], dim=-1)
        
        assert delta_q.shape == (B, 4, 256)
        assert expected_scorer_features.shape == (B, 4, 768)
        
        logits, diagnostics = model.forward_classification("single", video, text, mask, vjepa_video=vjepa, return_diagnostics=True)
        assert logits.shape == (B, 4)
        
        assert torch.allclose(diagnostics["delta_q"], delta_q, atol=1e-5)
        assert torch.allclose(diagnostics["q_initial_norm"], q_initial_norm, atol=1e-5)
        assert torch.allclose(diagnostics["q_final"], query, atol=1e-5)

def test_gradients():
    model = create_model()
    model.train()
    
    B = 2
    video = torch.randn(B, 6, 64, 512, requires_grad=True)
    vjepa = torch.randn(B, 4, 32, 1024, requires_grad=True)
    text = torch.randn(B, 4, 512, requires_grad=True)
    mask = torch.ones(B, 6, dtype=torch.bool)
    
    logits, _ = model.forward_classification("emotion", video, text, mask, vjepa_video=vjepa, return_diagnostics=True)
    loss = logits.sum()
    loss.backward()
    
    for name, p in model.classification_scorers["emotion"].named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0
    
    assert model.query_decoder[0].ffn[0].weight.grad.abs().sum() > 0
    assert model.query_decoder[0].cross_attention[0].in_proj_weight.grad.abs().sum() > 0
    assert model.query_decoder[0].modality_fusion.score[1].weight.grad.abs().sum() > 0
    assert model.text_projection[1].weight.grad.abs().sum() > 0

def test_architectural_isolation():
    model = create_model()
    B = 2
    video = torch.randn(B, 6, 64, 512)
    vjepa = torch.randn(B, 4, 32, 1024)
    text = torch.randn(B, 4, 512)
    mask = torch.ones(B, 6, dtype=torch.bool)
    
    option, count = model.forward_multi(video, text, mask, vjepa_video=vjepa)
    assert option.shape == (B, 4)
    assert count.shape == (B, 4)
    
    seq = model.forward_sequence(video, text, mask, vjepa_video=vjepa)
    assert seq.shape == (B, 64, 5) # 64 windows, 4 options + 1 blank
    
    assert len(model.query_decoder[0].cross_attention) == 4
    assert model.query_decoder[0].STREAM_ATTENTION_GROUPS == (0, 0, 0, 0, 1, 1, 1, 1, 2, 3)
    
    s1 = model.classification_scorers["single"][1].weight
    s2 = model.classification_scorers["emotion"][1].weight
    assert id(s1) != id(s2)

def test_fresh_initialization():
    # Model instantiation is fresh
    torch.manual_seed(42)
    m1 = create_model()
    torch.manual_seed(42)
    m2 = create_model()
    
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2)
    
    # This proves that we can instantiate it from scratch without loading checkpoints.
