"""Native-rate ten-stream retrieval, four visual pairs, then six-way fusion."""

from __future__ import annotations

import math

import torch
from torch import nn

from .joint_multi import cardinality_features, cardinality_head
from .option_scorers import SINGLE_ANSWER_SCORER, single_answer_scorer
from .limu_features import IMU_ENCODER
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
    # Ten retrieval calls remain independent; only the backbone-specific rule is shared.
    STREAM_ATTENTION_GROUPS = (0, 0, 0, 0, 1, 1, 1, 1, 2, 3)

    def __init__(self, hidden, heads, dropout):
        super().__init__()
        self.action_norm = nn.LayerNorm(hidden)
        self.action_attention = nn.MultiheadAttention(
            hidden, heads, dropout=dropout, batch_first=True
        )
        self.query_norm = nn.LayerNorm(hidden)
        self.memory_norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(10)])
        self.cross_attention = nn.ModuleList(
            [
                nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
                for _ in range(4)
            ]
        )
        self.pair_fusions = nn.ModuleList([EvidenceFusion(hidden, 2) for _ in range(4)])
        self.modality_fusion = EvidenceFusion(hidden, 6)
        self.ffn_norm = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
        )
        self.dropout = nn.Dropout(dropout)

    def cross_attention_for_stream(self, stream_index):
        return self.cross_attention[self.STREAM_ATTENTION_GROUPS[stream_index]]

    def forward(self, query, streams, token_weights, category):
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
                q, memory, memory * weights[..., None], key_padding_mask=~safe, need_weights=False
            )[0]
            retrieved.append(update.masked_fill(~present[:, None, None], 0))
            available.append(present)
        availability = torch.stack(available, 1)
        conditioning = q + category[:, None]
        evidence, pair_weights = [], []
        for i, fusion in enumerate(self.pair_fusions):
            pair = torch.stack([retrieved[i], retrieved[i + 4]], 2)
            fused, weights = fusion(conditioning, pair, availability[:, [i, i + 4]])
            evidence.append(fused)
            pair_weights.append(weights)
        evidence.extend(retrieved[8:])
        evidence = torch.stack(evidence, 2)
        six_valid = torch.cat([availability[:, :4] | availability[:, 4:8], availability[:, 8:]], 1)
        update, modality_weights = self.modality_fusion(conditioning, evidence, six_valid)
        query = query + self.dropout(update)
        query = query + self.dropout(self.ffn(self.ffn_norm(query)))
        return (
            query.reshape(original_shape),
            evidence,
            {
                "pair_weights": torch.stack(pair_weights, 2),
                "modality_weights": modality_weights,
            },
        )


class SharedCategoryMISTHead(nn.Module):
    """Two decoder layers with ten independent memories and hierarchical fusion."""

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
        architecture_version=31,
        multi_formulation="joint_15_set_v1",
        single_choice_scorer=SINGLE_ANSWER_SCORER,
    ):
        super().__init__()
        if single_choice_scorer != SINGLE_ANSWER_SCORER:
            raise ValueError("This head requires the LayerNorm + MLP64 single-answer scorer")
        from .stage2_head import TRAINABLE_CATEGORIES, DilatedTemporalSequenceEncoder

        if architecture_version != 31:
            raise ValueError(
                "This head requires Format-31 shared retrieval and expanded cardinality"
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
            [HierarchicalDecoderBlock(hidden_dimension, heads, dropout) for _ in range(iterations)]
        )
        self.final_norm = nn.LayerNorm(hidden_dimension)
        self.classification_scorers = nn.ModuleDict(
            {c: single_answer_scorer(hidden_dimension, dropout) for c in SINGLE_CHOICE_CATEGORIES}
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
        # Construct last so initialization of all existing parameters is unchanged.
        from .motionbert import ENCODER
        if skeleton_encoder == ENCODER:
            self.skeleton_z_adapter = nn.Sequential(
                nn.LayerNorm(68), nn.Linear(68, 64), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(64, hidden_dimension),
            )
            nn.init.zeros_(self.skeleton_z_adapter[-1].weight)
            nn.init.zeros_(self.skeleton_z_adapter[-1].bias)

    def _streams(self, video, text, modality_mask, vjepa_video):
        from .motionbert import ENCODER
        from .motionbert_batch import MotionBatch
        sidecar = video if isinstance(video, MotionBatch) else None
        if self.skeleton_encoder == ENCODER:
            if sidecar is None:
                raise ValueError("MotionBERT requires explicit Z and validity sidecars")
            video = sidecar.video
            if sidecar.depth.shape != (len(video), 64, 68) or sidecar.valid.shape != (len(video), 64):
                raise ValueError("Invalid MotionBERT sidecar shapes")
        elif sidecar is not None:
            raise ValueError("MotionBERT cache supplied to another skeleton encoder")
        if video.ndim != 4 or video.shape[1:] != (6, 64, 512):
            raise ValueError("Expected [B,6,64,512] native IV2/IMU/skeleton features")
        if vjepa_video is None or vjepa_video.shape != (
            video.shape[0],
            4,
            32,
            self.config["vjepa_dimension"],
        ):
            raise ValueError("Expected [B,4,32,D] native V-JEPA features")
        if modality_mask.shape != video.shape[:2] or not modality_mask.any(1).all():
            raise ValueError("Each example needs an available modality")
        initial = self.embedding_dropout(self.text_projection(text))
        sources = [video[:, i] for i in range(4)] + [vjepa_video[:, i] for i in range(4)]
        streams = [
            projection(source)
            for projection, source in zip(self.stream_projections, sources, strict=True)
        ]
        weights = [
            ((s.abs().sum(-1) > 0) & modality_mask[:, i % 4, None]).to(video.dtype)
            for i, s in enumerate(sources)
        ]
        imu, relevance, _ = self.limu_projection(video[:, 4], initial)
        skeleton = self.skeleton_projection(video[:, 5])
        if sidecar is not None:
            skeleton = skeleton + self.skeleton_z_adapter(sidecar.depth)
        streams.extend([imu, skeleton])
        weights.extend(
            [
                relevance * modality_mask[:, 4, None],
                (sidecar.valid if sidecar is not None else video[:, 5].abs().sum(-1) > 0
                 ).to(video.dtype) * modality_mask[:, 5, None],
            ]
        )
        streams = [
            self.embedding_dropout(
                s + positions(s.shape[1], s.shape[2], s) + self.modality_embedding[i]
            ).masked_fill(~(weights[i] > 0)[..., None], 0)
            for i, s in enumerate(streams)
        ]
        return initial, streams, weights

    def _decode(self, query, streams, weights, category):
        ids = torch.full(
            (query.shape[0],),
            self.categories.index(category),
            device=query.device,
            dtype=torch.long,
        )
        conditioning = self.category_embedding(ids)
        for block in self.query_decoder:
            query, evidence, diagnostics = block(query, streams, weights, conditioning)
        return self.final_norm(query), evidence, diagnostics

    def _encode(
        self,
        video,
        text,
        modality_mask,
        *,
        vjepa_video=None,
        category="single",
        return_weights=False,
    ):
        initial, streams, weights = self._streams(video, text, modality_mask, vjepa_video)
        query, evidence, diagnostics = self._decode(initial, streams, weights, category)
        result = (initial, query, evidence)
        return (*result, diagnostics) if return_weights else result

    def forward_classification(self, category, video, text, modality_mask, *, vjepa_video=None):
        _, query, _ = self._encode(
            video, text, modality_mask, vjepa_video=vjepa_video, category=category
        )
        return self.classification_scorers[category](query).squeeze(-1)

    def forward_multi(self, video, text, modality_mask, *, vjepa_video=None):
        _, query, _ = self._encode(
            video, text, modality_mask, vjepa_video=vjepa_video, category="multi"
        )
        # Independent membership logits; no softmax over answer options.
        option = self.multi_option_scorer(query).squeeze(-1)
        count = self.multi_cardinality_rho(cardinality_features(query, option))
        return option, count

    def forward_sequence(
        self, video, text, modality_mask, *, vjepa_video=None, return_diagnostics=False
    ):
        if text.shape[1] != 4:
            raise ValueError("Sequence decoding requires four action candidates")
        initial, streams, weights = self._streams(video, text, modality_mask, vjepa_video)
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
