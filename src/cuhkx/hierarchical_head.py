"""Multi-resolution 18-stream retrieval followed by hierarchical fusion."""

from __future__ import annotations

import math

import torch
from torch import nn

from .emotion_temporal import EmotionMemoryAdapter
from .joint_multi import cardinality_features, cardinality_head
from .limu_features import IMU_ENCODER
from .option_scorers import (
    DELTA_SINGLE_ANSWER_SCORER,
    SINGLE_ANSWER_SCORER,
    delta_single_answer_scorer,
    single_answer_scorer,
)
from .sensor_fusion import LimuSensorProjection
from .stage2 import SINGLE_CHOICE_CATEGORIES


def positions(windows, hidden, reference):
    """Common recording clock for native 32- and 64-window streams."""
    time = (torch.arange(windows, device=reference.device).float() + 0.5) * 64 / windows
    frequency = torch.exp(
        torch.arange(0, hidden, 2, device=reference.device).float() * (-math.log(10000.0) / hidden)
    )
    angles = time[:, None] * frequency[None]
    result = reference.new_zeros(windows, hidden)
    result[:, 0::2] = angles.sin().to(reference.dtype)
    result[:, 1::2] = angles[:, : hidden // 2].cos().to(reference.dtype)
    return result


class EvidenceFusion(nn.Module):
    """Candidate/category-dependent fusion with exact availability masking."""

    def __init__(self, hidden, count):
        super().__init__()
        self.identity = nn.Parameter(torch.randn(count, hidden) * 0.02)
        self.score = nn.Sequential(
            nn.LayerNorm(hidden * 2), nn.Linear(hidden * 2, 64), nn.GELU(), nn.Linear(64, 1)
        )

    def forward(self, query, evidence, valid):
        tagged = evidence + self.identity
        logits = self.score(torch.cat([query.unsqueeze(2).expand_as(tagged), tagged], -1))
        logits = logits.squeeze(-1).masked_fill(~valid[:, None], -1e4)
        weights = logits.softmax(-1) * valid[:, None]
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
        return (evidence * weights[..., None]).sum(2), weights


class HierarchicalDecoderBlock(nn.Module):
    # IV2 64/16/8 share one attention module, as do the four V-JEPA streams.
    # IMU and skeleton retain their own modules.  There are 18 calls but only
    # four trainable cross-attention parameter sets per decoder block.
    STREAM_ATTENTION_GROUPS = (0,) * 12 + (1,) * 4 + (2, 3)

    def __init__(self, hidden, heads, dropout, category_count=0):
        super().__init__()
        self.action_norm = nn.LayerNorm(hidden)
        self.action_attention = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True
        )
        self.query_norm = nn.LayerNorm(hidden)
        self.memory_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(18)])
        self.cross_attention = nn.ModuleList(
            [
                nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
                for _ in range(4)
            ]
        )
        self.pair_fusions = nn.ModuleList([EvidenceFusion(hidden, 2) for _ in range(4)])
        self.modality_fusion = EvidenceFusion(hidden, 6)
        # Keep the parent's RNG stream for every pre-existing parameter so a
        # seed-matched run isolates the new resolution-fusion parameters.
        with torch.random.fork_rng(devices=[]):
            self.resolution_fusions = nn.ModuleList(
                [EvidenceFusion(hidden, 3) for _ in range(4)]
            )
        self.ffn_norm = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
        )
        self.dropout = nn.Dropout(dropout)
        if category_count:
            self.category_gamma = nn.Parameter(torch.zeros(category_count, hidden))
            self.category_beta = nn.Parameter(torch.zeros(category_count, hidden))
        else:
            self.register_parameter("category_gamma", None)
            self.register_parameter("category_beta", None)

    def cross_attention_for_stream(self, stream_index):
        return self.cross_attention[self.STREAM_ATTENTION_GROUPS[stream_index]]

    def forward(self, query, streams, token_weights, category, category_ids=None):
        original_shape = query.shape
        if query.ndim == 4:
            b, c, t, h = query.shape
            actions = query.permute(0, 2, 1, 3).reshape(b * t, c, h)
        else:
            actions = query
        normalized = self.action_norm(actions)
        related = self.action_attention(normalized, normalized, normalized, need_weights=False)[0]
        actions = actions + self.dropout(related)
        if query.ndim == 4:
            query = actions.reshape(b, t, c, h).permute(0, 2, 1, 3)
        else:
            query = actions
        query = query.reshape(query.shape[0], -1, query.shape[-1])
        q = self.query_norm(query)
        retrieval_query = q
        if self.category_gamma is not None:
            if category_ids is None:
                raise ValueError("Category-conditioned retrieval requires category IDs")
            retrieval_query = (
                (1 + self.category_gamma[category_ids, None]) * q
                + self.category_beta[category_ids, None]
            )
        retrieved, available = [], []
        for stream_index, (norm, stream, weights) in enumerate(
            zip(self.memory_norms, streams, token_weights, strict=True)
        ):
            attention = self.cross_attention_for_stream(stream_index)
            valid = weights > 0
            present = valid.any(-1)
            safe = valid.clone()
            safe[~present, 0] = True
            memory = norm(stream).masked_fill(~valid[..., None], 0)
            update = attention(
                retrieval_query, memory, memory * weights[..., None],
                key_padding_mask=~safe, need_weights=False
            )[0]
            retrieved.append(update.masked_fill(~present[:, None, None], 0))
            available.append(present)
        availability = torch.stack(available, 1)
        conditioning = q + category[:, None]
        iv2_evidence, resolution_weights, resolution_valid = [], [], []
        for i, fusion in enumerate(self.resolution_fusions):
            resolution_indices = [i, i + 4, i + 8]
            resolution = torch.stack([retrieved[j] for j in resolution_indices], 2)
            fused, weights = fusion(
                conditioning, resolution, availability[:, resolution_indices]
            )
            iv2_evidence.append(fused)
            resolution_weights.append(weights)
            resolution_valid.append(availability[:, resolution_indices].any(1))

        evidence, pair_weights = [], []
        for i, fusion in enumerate(self.pair_fusions):
            pair = torch.stack([iv2_evidence[i], retrieved[i + 12]], 2)
            valid = torch.stack([resolution_valid[i], availability[:, i + 12]], 1)
            fused, weights = fusion(conditioning, pair, valid)
            evidence.append(fused)
            pair_weights.append(weights)
        evidence.extend(retrieved[16:])
        evidence = torch.stack(evidence, 2)
        visual_valid = torch.stack(resolution_valid, 1) | availability[:, 12:16]
        six_valid = torch.cat([visual_valid, availability[:, 16:]], 1)
        update, modality_weights = self.modality_fusion(conditioning, evidence, six_valid)
        query = query + self.dropout(update)
        query = query + self.dropout(self.ffn(self.ffn_norm(query)))
        return (
            query.reshape(original_shape),
            evidence,
            {
                "resolution_weights": torch.stack(resolution_weights, 2),
                "pair_weights": torch.stack(pair_weights, 2),
                "modality_weights": modality_weights,
            },
        )


class SharedCategoryMISTHead(nn.Module):
    """Two decoder layers with 18 retrieval calls and hierarchical fusion."""

    def __init__(
        self,
        input_dimension,
        modalities,
        *,
        vjepa_dimension=1024,
        visual_fusion_mode="hierarchical_native",
        hidden_dimension=256,
        heads=4,
        iterations=2,
        dropout=0.1,
        temporal_encoder_layers=0,
        sensor_modalities=2,
        imu_encoder=IMU_ENCODER,
        skeleton_encoder="handcrafted",
        sequence_decoder="ctc",
        sequence_temporal_layers=2,
        architecture_version=32,
        multi_formulation="joint_15_set_v1",
        single_choice_scorer=DELTA_SINGLE_ANSWER_SCORER,
        decoder_adaptation="category_film_adapter_v1",
        emotion_memory_adapter="temporal",
        multi_probability_fusion="combination_03_multi_07_v1",
        iv2_resolutions=(64, 16, 8),
        iv2_resolution_fusion="evidence_fusion_v1",
    ):
        super().__init__()
        if single_choice_scorer not in (SINGLE_ANSWER_SCORER, DELTA_SINGLE_ANSWER_SCORER):
            raise ValueError("This head requires one of the supported single-answer scorers")
        from .stage2_head import TRAINABLE_CATEGORIES, DilatedTemporalSequenceEncoder

        if architecture_version != 32:
            raise ValueError(
                "This head requires Format-32 multi-resolution retrieval"
            )
        if (input_dimension, modalities, sensor_modalities) != (512, 6, 2):
            raise ValueError("Hierarchical head requires four visual streams, IMU and skeleton")
        if imu_encoder != IMU_ENCODER:
            raise ValueError("Rebuild IMU features with the twelve-field v2 cache")
        if temporal_encoder_layers != 0 or visual_fusion_mode != "hierarchical_native":
            raise ValueError("Hierarchical head uses native timelines and no sensor Transformers")
        if sequence_decoder not in ("ctc", "drop_dtw"):
            raise ValueError("Unsupported sequence decoder")
        if hidden_dimension % heads or iterations < 1:
            raise ValueError("Invalid decoder width or depth")
        if decoder_adaptation not in ("none", "category_film_adapter_v1"):
            raise ValueError("Unsupported decoder adaptation")
        if decoder_adaptation != "none" and iterations < 2:
            raise ValueError("Category residual adapters require a second decoder block")
        if emotion_memory_adapter not in ("none", "temporal", "framewise"):
            raise ValueError("Unsupported emotion memory adapter")
        if multi_probability_fusion not in ("none", "combination_03_multi_07_v1"):
            raise ValueError("Unsupported Multi probability fusion")
        if tuple(iv2_resolutions) != (64, 16, 8):
            raise ValueError("Format-32 requires IV2 resolutions (64,16,8)")
        if iv2_resolution_fusion != "evidence_fusion_v1":
            raise ValueError("Format-32 requires query-conditioned EvidenceFusion")
        self.config = dict(
            input_dimension=input_dimension,
            modalities=modalities,
            vjepa_dimension=vjepa_dimension,
            visual_fusion_mode=visual_fusion_mode,
            hidden_dimension=hidden_dimension,
            heads=heads,
            iterations=iterations,
            dropout=dropout,
            temporal_encoder_layers=0,
            sensor_modalities=2,
            imu_encoder=imu_encoder,
            skeleton_encoder=skeleton_encoder,
            sequence_decoder=sequence_decoder,
            sequence_temporal_layers=sequence_temporal_layers,
            architecture_version=architecture_version,
            single_choice_scorer=single_choice_scorer,
            decoder_adaptation=decoder_adaptation,
            emotion_memory_adapter=emotion_memory_adapter,
            multi_probability_fusion=multi_probability_fusion,
            iv2_resolutions=(64, 16, 8),
            iv2_resolution_fusion=iv2_resolution_fusion,
        )
        if multi_formulation != "joint_15_set_v1":
            raise ValueError("This branch requires joint_15_set_v1 Multi prediction")
        self.config["multi_formulation"] = multi_formulation
        self.sequence_decoder = sequence_decoder
        self.skeleton_encoder = skeleton_encoder
        self.multi_calibration = None
        self.categories = tuple(TRAINABLE_CATEGORIES)
        self.text_projection = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, hidden_dimension, bias=False),
            nn.LayerNorm(hidden_dimension),
        )
        self.stream_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, hidden_dimension, bias=False),
                    nn.LayerNorm(hidden_dimension),
                )
                for width in [512] * 4 + [vjepa_dimension] * 4
            ]
        )
        self.limu_projection = LimuSensorProjection(hidden_dimension, dropout)
        self.skeleton_projection = nn.Sequential(
            nn.LayerNorm(512),
            nn.Linear(512, hidden_dimension, bias=False),
            nn.LayerNorm(hidden_dimension),
        )
        self.modality_embedding = nn.Parameter(torch.randn(10, hidden_dimension) * 0.02)
        self.category_embedding = nn.Embedding(len(self.categories), hidden_dimension)
        self.embedding_dropout = nn.Dropout(dropout)
        self.query_decoder = nn.ModuleList(
            [
                HierarchicalDecoderBlock(
                    hidden_dimension, heads, dropout,
                    category_count=len(self.categories) if decoder_adaptation != "none" else 0,
                )
                for _ in range(iterations)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dimension)
        
        scorer_factory = (
            delta_single_answer_scorer
            if single_choice_scorer == DELTA_SINGLE_ANSWER_SCORER else single_answer_scorer
        )
        self.classification_scorers = nn.ModuleDict(
            {c: scorer_factory(hidden_dimension, dropout) for c in SINGLE_CHOICE_CATEGORIES}
        )
        self.multi_option_scorer = nn.Linear(hidden_dimension, 1)
        self.multi_cardinality_rho = cardinality_head(hidden_dimension, dropout)
        self.sequence_memory_norm = nn.LayerNorm(hidden_dimension)
        self.sequence_alignment_query = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.sequence_alignment_key = nn.Linear(hidden_dimension, hidden_dimension, bias=False)
        self.sequence_temporal_encoder = DilatedTemporalSequenceEncoder(
            hidden_dimension, layers=sequence_temporal_layers, dropout=dropout
        )
        if sequence_decoder == "ctc":
            self.sequence_blank_scorer = nn.Linear(hidden_dimension, 1)
        self.category_adapters = nn.ModuleDict()
        if decoder_adaptation != "none":
            # Preserve initialization and subsequent training RNG of the parent model.
            with torch.random.fork_rng(devices=[]):
                for category in self.categories:
                    adapter = nn.Sequential(
                        nn.LayerNorm(hidden_dimension),
                        nn.Linear(hidden_dimension, 32),
                        nn.GELU(),
                        nn.Linear(32, hidden_dimension),
                    )
                    nn.init.zeros_(adapter[-1].weight)
                    nn.init.zeros_(adapter[-1].bias)
                    self.category_adapters[category] = adapter
        self.emotion_memory_adapter = None
        if emotion_memory_adapter != "none":
            with torch.random.fork_rng(devices=[]):
                self.emotion_memory_adapter = EmotionMemoryAdapter(
                    hidden_dimension, emotion_memory_adapter
                )

    def _streams(self, video, text, modality_mask, vjepa_video, iv2_video_16, iv2_video_8):
        if video.ndim != 4 or video.shape[1:] != (6, 64, 512):
            raise ValueError("Expected [B,6,64,512] native IV2/IMU/skeleton features")
        if vjepa_video is None or vjepa_video.shape != (
            video.shape[0],
            4,
            32,
            self.config["vjepa_dimension"],
        ):
            raise ValueError("Expected [B,4,32,D] native V-JEPA features")
        if iv2_video_16 is None or iv2_video_16.shape != (video.shape[0], 4, 16, 512):
            raise ValueError("Expected [B,4,16,512] InternVideo2 features")
        if iv2_video_8 is None or iv2_video_8.shape != (video.shape[0], 4, 8, 512):
            raise ValueError("Expected [B,4,8,512] InternVideo2 features")
        if modality_mask.shape != video.shape[:2] or not modality_mask.any(1).all():
            raise ValueError("Each example needs an available modality")
        initial = self.embedding_dropout(self.text_projection(text))
        iv2_sources = [
            resolution[:, i]
            for resolution in (video[:, :4], iv2_video_16, iv2_video_8)
            for i in range(4)
        ]
        vjepa_sources = [vjepa_video[:, i] for i in range(4)]
        sources = iv2_sources + vjepa_sources
        streams = [
            self.stream_projections[i % 4](source)
            for i, source in enumerate(iv2_sources)
        ] + [
            self.stream_projections[i + 4](source)
            for i, source in enumerate(vjepa_sources)
        ]
        weights = [
            ((source.abs().sum(-1) > 0) & modality_mask[:, i % 4, None]).to(video.dtype)
            for i, source in enumerate(sources)
        ]
        imu, relevance, _ = self.limu_projection(video[:, 4], initial)
        streams.extend([imu, self.skeleton_projection(video[:, 5])])
        weights.extend(
            [
                relevance * modality_mask[:, 4, None],
                (video[:, 5].abs().sum(-1) > 0).to(video.dtype) * modality_mask[:, 5, None],
            ]
        )
        modality_indices = list(range(4)) * 3 + list(range(4, 10))
        streams = [
            self.embedding_dropout(
                s
                + positions(s.shape[1], s.shape[2], s)
                + self.modality_embedding[modality_indices[i]]
            ).masked_fill(~(weights[i] > 0)[..., None], 0)
            for i, s in enumerate(streams)
        ]
        return initial, streams, weights

    def _decode(self, query, streams, weights, category):
        if category == "emotion" and self.emotion_memory_adapter is not None:
            streams = [
                self.emotion_memory_adapter(stream, weight > 0)
                for stream, weight in zip(streams, weights, strict=True)
            ]
        ids = torch.full(
            (query.shape[0],),
            self.categories.index(category),
            device=query.device,
            dtype=torch.long,
        )
        conditioning = self.category_embedding(ids)
        for index, block in enumerate(self.query_decoder):
            query, evidence, diagnostics = block(
                query, streams, weights, conditioning, category_ids=ids
            )
            if index == 1 and self.category_adapters:
                query = query + self.category_adapters[category](query)
        return self.final_norm(query), evidence, diagnostics

    def _encode(
        self,
        video,
        text,
        modality_mask,
        *,
        vjepa_video=None,
        iv2_video_16=None,
        iv2_video_8=None,
        category="single",
        return_weights=False,
    ):
        initial, streams, weights = self._streams(
            video, text, modality_mask, vjepa_video, iv2_video_16, iv2_video_8
        )
        query, evidence, diagnostics = self._decode(initial, streams, weights, category)
        result = (initial, query, evidence)
        return (*result, diagnostics) if return_weights else result

    def forward_classification(
        self, category, video, text, modality_mask, *,
        vjepa_video=None, iv2_video_16=None, iv2_video_8=None,
        return_diagnostics=False,
    ):
        initial, query, _ = self._encode(
            video, text, modality_mask, vjepa_video=vjepa_video,
            iv2_video_16=iv2_video_16, iv2_video_8=iv2_video_8, category=category
        )
        diagnostics = {}
        if self.config["single_choice_scorer"] == DELTA_SINGLE_ANSWER_SCORER:
            q_initial_norm = self.final_norm(initial)
            delta_q = query - q_initial_norm
            scorer_features = torch.cat([query, delta_q, query * delta_q], dim=-1)
            logits = self.classification_scorers[category](scorer_features).squeeze(-1)
            
            if return_diagnostics:
                with torch.no_grad():
                    norm_initial = torch.linalg.norm(q_initial_norm, dim=-1)
                    norm_final = torch.linalg.norm(query, dim=-1)
                    norm_delta = torch.linalg.norm(delta_q, dim=-1)
                    cos_sim = torch.nn.functional.cosine_similarity(q_initial_norm, query, dim=-1)
                    
                    diagnostics = {
                        "q_initial_norm": q_initial_norm,
                        "q_final": query,
                        "delta_q": delta_q,
                        "norm_initial_mean": norm_initial.mean(),
                        "norm_final_mean": norm_final.mean(),
                        "norm_delta_mean": norm_delta.mean(),
                        "ratio_mean": (norm_delta / norm_final.clamp_min(1e-8)).mean(),
                        "cos_sim_mean": cos_sim.mean(),
                    }
        else:
            logits = self.classification_scorers[category](query).squeeze(-1)
            
        if return_diagnostics:
            return logits, diagnostics
        return logits

    def forward_multi(
        self, video, text, modality_mask, *, vjepa_video=None,
        iv2_video_16=None, iv2_video_8=None,
    ):
        """The original four-query membership/cardinality path."""
        if text.ndim != 3 or text.shape[1:] != (4, 512):
            raise ValueError("Multi membership prediction requires four option queries")
        _, query, _ = self._encode(
            video, text, modality_mask, vjepa_video=vjepa_video,
            iv2_video_16=iv2_video_16, iv2_video_8=iv2_video_8, category="multi"
        )
        # Independent membership logits; no softmax over answer options.
        option = self.multi_option_scorer(query).squeeze(-1)
        count = self.multi_cardinality_rho(cardinality_features(query, option))
        return option, count

    def forward_multi_distribution(
        self, video, text, modality_mask, *, multi_text=None, vjepa_video=None,
        iv2_video_16=None, iv2_video_8=None,
    ):
        """Return fused log P(set), old option/count logits, and Combination logits.

        Both distributions use MULTI_COMBINATIONS order. Training and inference
        use the same arithmetic probability mixture, evaluated stably in log space.
        """
        from .stage2_head import _multi_set_log_probabilities
        from .multi_calibration import temperature_pair

        option, count = self.forward_multi(
            video, text, modality_mask, vjepa_video=vjepa_video,
            iv2_video_16=iv2_video_16, iv2_video_8=iv2_video_8,
        )
        option_t, count_t = temperature_pair(self.multi_calibration)
        old_log_p = _multi_set_log_probabilities(option / option_t, count / count_t)
        if self.config["multi_probability_fusion"] == "none":
            return old_log_p, option, count, torch.zeros_like(old_log_p)
        if multi_text is None or multi_text.shape != (text.shape[0], 15, 512):
            raise ValueError("Multi fusion requires 15 encoded Combination queries [B,15,512]")
        if not torch.isfinite(multi_text).all() or (multi_text.norm(dim=-1) == 0).any():
            raise ValueError("Multi Combination queries are missing/invalid; rebuild the text cache")
        combination = self.forward_classification(
            "combination", video, multi_text, modality_mask, vjepa_video=vjepa_video,
            iv2_video_16=iv2_video_16, iv2_video_8=iv2_video_8,
        )
        fused = torch.logaddexp(
            combination.log_softmax(-1) + math.log(0.3), old_log_p + math.log(0.7),
        )
        return fused, option, count, combination

    def forward_sequence(
        self, video, text, modality_mask, *, vjepa_video=None,
        iv2_video_16=None, iv2_video_8=None, return_diagnostics=False
    ):
        if text.shape[1] != 4:
            raise ValueError("Sequence decoding requires four action candidates")
        initial, streams, weights = self._streams(
            video, text, modality_mask, vjepa_video, iv2_video_16, iv2_video_8
        )
        # Time-conditioned queries retrieve from unchanged native memories.
        query = initial[:, :, None] + positions(64, initial.shape[-1], initial)[None, None]
        timeline, evidence, diagnostics = self._decode(query, streams, weights, "sequence")
        timeline = self.sequence_temporal_encoder(self.sequence_memory_norm(timeline))
        scores = torch.einsum(
            "bch,bcth->btc",
            self.sequence_alignment_query(initial),
            self.sequence_alignment_key(timeline),
        ) / math.sqrt(initial.shape[-1])
        if self.sequence_decoder == "ctc":
            scores = torch.cat([scores, self.sequence_blank_scorer(timeline.mean(1))], -1)
        if return_diagnostics:
            fused = (evidence * diagnostics["modality_weights"][..., None]).sum(2)
            diagnostics.update(
                cluster_video=fused.reshape(video.shape[0], 4, 64, -1).mean(1), cluster_text=initial
            )
            return scores, diagnostics
        return scores
