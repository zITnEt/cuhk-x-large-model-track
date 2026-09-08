"""Generate the final evidence report without attributing joint changes causally."""

# ruff: noqa: E501 -- report prose remains readable as complete sentences
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def write_report(root):
    root = Path(root)
    def read(name):
        return json.loads((root / name).read_text())
    experiment = read("experiment.json")
    winner = read("best_trial.json")
    final = read("final_200/result.json")
    table = pd.read_csv(root / "search_summary.csv")
    selected = root / f"trial_{winner['trial']['id']:03d}/selected_diagnostics"
    train_emotion = json.loads((selected / "emotion_train_summary.json").read_text())
    val_emotion = json.loads((selected / "emotion_validation_summary.json").read_text())
    with np.load(selected / "emotion_validation_embeddings.npz") as dense:
        fusion = dense["modality_weights"].mean(axis=(0, 1)).tolist()
        by_subject = {
            str(s): dense["modality_weights"][dense["subjects"] == s].mean(axis=(0, 1)).tolist()
            for s in np.unique(dense["subjects"])
        }
    baseline = dict(
        single=0.8313,
        multi=0.5153,
        sequence=0.3387,
        emotion=0.4233,
        combination=0.8438,
        object_interaction=0.8462,
    )
    comparison = {
        c: dict(
            trial36_reference=v,
            new=winner["report"][c]["validation_exact_accuracy"],
            delta_pp=100 * (winner["report"][c]["validation_exact_accuracy"] - v),
        )
        for c, v in baseline.items()
    }
    parent_file = (
        Path(experiment["data_project"])
        / "artifacts/models/joint_set_cardinality_full_refit/result.json"
    )
    parent = json.loads(parent_file.read_text()) if parent_file.exists() else None
    evidence = dict(
        branch=experiment["branch"],
        git_sha=final["provenance"]["implementation_commit"],
        selected_hyperparameters=winner["trial"]["hyperparameters"],
        best_trial=winner,
        final_refit=final,
        parameters=read("parameter_report.json"),
        motionbert=read("motionbert/cache_manifest.json"),
        split_sha256=experiment["split_sha256"],
        subject_counts=read("subject_counts.json"),
        train_extraction=read("motionbert/train_extraction_stats.json"),
        test_extraction=read("motionbert/test_extraction_stats.json"),
        emotion_train=train_emotion,
        emotion_validation=val_emotion,
        modality_order=["Depth", "Depth_Color", "IR", "Thermal", "IMU", "Skeleton"],
        emotion_validation_fusion_weights=fusion,
        fusion_by_subject=by_subject,
        probe=read("subject_probe.json"),
        category_comparison=comparison,
        parent_baseline=parent,
        parent_comparison_scope="Parent result is all-data TRAIN accuracy; not held-out validation",
        trial36_reference=dict(
            exact=0.6524, macro=0.6331, emotion_train=0.8437, emotion_validation=0.4233
        ),
        attribution="MotionBERT+Z and V-REx changed together; their individual causal effects cannot be separated",
        missing_comparisons=[
            "Matched baseline subject-probe and per-subject risk statistics",
            "Matched baseline fusion weights; no measured increase/decrease available",
        ],
        submission=read("final_200/submission/provenance.json"),
    )
    (root / "final_report.json").write_text(json.dumps(evidence, indent=2))
    hp = winner["trial"]["hyperparameters"]
    gap = winner["emotion_train_at_best"] - winner["emotion_val_at_best"]
    questions = [
        f"Overall validation exact: {winner['validation']['exact']:.2%} versus 65.24%; macro {winner['validation']['macro']:.2%} versus 63.31%.",
        f"Skeleton's mean Emotion fusion weight is {fusion[-1]:.4f}. Direction of change is unknown without matched baseline weights.",
        f"Emotion validation {winner['emotion_val_at_best']:.2%}, baseline 42.33%; combined intervention, not isolated MotionBERT effect.",
        f"Sequence validation {comparison['sequence']['new']:.2%}, baseline 33.87%; exact order and pairwise metrics are retained.",
        f"Multi validation {comparison['multi']['new']:.2%}, baseline 51.53%; cardinality and exact-set diagnostics remain in best_trial.json.",
        f"Emotion gap {gap:.2%}, baseline approximately 42.04 percentage points.",
        f"Emotion exceeds 42.33%: {winner['emotion_val_at_best'] > 0.4233}.",
        f"Emotion train decreased and validation improved: {winner['emotion_train_at_best'] < 0.8437 and winner['emotion_val_at_best'] > 0.4233}.",
        f"Training-subject risk variance is {train_emotion['subject_risk_variance']:.6f}; baseline variance was not supplied.",
        f"Held-out-subject risk variance is {val_emotion['subject_risk_variance']:.6f}; baseline consistency comparison remains unavailable.",
        "Subject probe is analysis-only and saved in subject_probe.json. A reduction in identity cannot be established without the same baseline probe.",
        "Per-class confusion matrices are saved for train/validation. Matched baseline class counts are needed to establish class-specific changes.",
        f"Category changes in percentage points: { {c: round(v['delta_pp'], 2) for c, v in comparison.items()} }.",
        f"Selected hyperparameters: {json.dumps(hp, sort_keys=True)}.",
        f"Selected lambda_vrex: {hp['lambda_vrex']}.",
        f"Warmup fraction: {hp['vrex_warmup_fraction']}; ramp spans {100 * hp['vrex_warmup_fraction']} search / {200 * hp['vrex_warmup_fraction']} refit epochs.",
        "Exact full pretrained checkpoint, revision, config and SHA256 are in motionbert/cache_manifest.json.",
        "XY normalization is one segment-wide isotropic q01/q99 bounding square, no per-frame centering, clipping, rotation or perspective projection. Third channel is observation validity.",
        "Z is preserved as root-relative per-joint mean, population standard deviation, delta mean and delta population standard deviation; 68 dimensions plus a zero-initialized residual adapter.",
        f"Parameters: {json.dumps(evidence['parameters'])}.",
        f"Selected development checkpoint: {winner['checkpoint']}, epoch {winner['best_epoch']}.",
        "Final refit uses the selected configuration, fresh weights and all 4,087 labeled questions for 200 epochs; constant learning rates match the parent protocol.",
        f"All artifacts are under {root}; submission is final_200/submission/submission.csv. No Kaggle upload was performed.",
    ]
    lines = [
        "# MotionBERT + Emotion V-REx final report",
        "",
        f"Branch: {evidence['branch']}",
        f"Git SHA: {evidence['git_sha']}",
        "",
        evidence["attribution"],
        "",
        "The actual parent cache used handcrafted Skeleton, despite the original ST-GCN++ assumption.",
        "The immediate parent has an all-data refit result, not a directly comparable held-out score.",
        "",
        "## Requested conclusions",
        "",
    ]
    lines.extend(f"{i}. {answer}" for i, answer in enumerate(questions, 1))
    lines.extend(
        [
            "",
            "## Top 10 configurations",
            "",
            "```csv",
            table.head(10).to_csv(index=False),
            "```",
            "",
            "## All 50 configurations",
            "",
            "```csv",
            table.to_csv(index=False),
            "```",
            "",
            "The complete machine-readable report, cache statistics, split, subjects, confusion matrices,",
            "probe, fusion weights, exact hashes and baseline records are preserved in final_report.json.",
        ]
    )
    (root / "final_report.md").write_text("\n".join(lines) + "\n")
    return evidence
