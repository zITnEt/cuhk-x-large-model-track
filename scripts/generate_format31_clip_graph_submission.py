"""Generate and validate CLIP-graph test answers from the Format31 epoch-100 model."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cuhkx import stage2_head as head
from cuhkx.clip_graph import ClipGraphReranker
from cuhkx.limu_search import sha256_file
from cuhkx.multi_calibration import temperature_pair
from cuhkx.sequence_ctc import sequence_ctc_permutation_scores
from cuhkx.submission import build_submission, validate_frame

PROJECT = Path(__file__).resolve().parents[1]
MODEL_ROOT = PROJECT / "artifacts/models/format31_holdout_20260907/final_best_completed_all_data"
VALIDATION_LEDGER = PROJECT / "artifacts/models/format31_holdout_20260907/laptop/trial_36/selected.predictions.jsonl"
TEST_FEATURES = PROJECT / "artifacts/features/stage2_test_hierarchical_aux12_v2.npz"
OUTPUT = PROJECT / "artifacts/submissions/format31_best_completed_all_data100_clip_graph.csv"


def decode(category, index):
    labels = head.MULTI_COMBINATION_LABELS if category == "multi" else (head.SEQUENCE_PERMUTATION_LABELS if category == "sequence" else list("ABCD"))
    return labels[int(index)]


def validation_strength(train):
    evidence = {}
    for line in VALIDATION_LEDGER.open(encoding="utf-8"):
        row = json.loads(line)
        if row["split"] != "validation": continue
        category = row["category"]
        if category == "multi":
            ev = {"parent_calibrated_opt": np.asarray(row["option_logits"]), "parent_set_scores": np.log(np.maximum(row["set_probabilities"], 1e-300))}
        elif category == "sequence":
            ev = {"parent_perm_scores": np.log(np.maximum(row["permutation_probabilities"], 1e-300))}
        else:
            probs = np.zeros(4)
            for label, value in zip(row["option_labels"], row["option_probabilities"], strict=True): probs["ABCD".index(label)] = value
            ev = {"parent_probs": probs, "parent_logits": np.log(np.maximum(probs, 1e-300))}
        evidence[row["qa_id"]] = ev
    graph = ClipGraphReranker(train, evidence)
    grid = []
    for strength in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0):
        adjusted = graph.rerank(lam=strength)
        correct = [decode(train.at[q, "category"], ev["prediction"]) == train.at[q, "answer"] for q, ev in adjusted.items()]
        grid.append({"lambda": strength, "rows": len(correct), "accuracy": float(np.mean(correct))})
    return max(grid, key=lambda row: (row["accuracy"], -row["lambda"])), grid


def main():
    torch.set_num_threads(4)
    train = pd.read_csv(PROJECT / "data/raw/Training/training_qa.csv").set_index("qa_id")
    best, grid = validation_strength(train)
    features = head.FeatureSet.load(TEST_FEATURES)
    checkpoint_path = MODEL_ROOT / "final_100e_test_compatible.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = head._load_saved_shared_head(checkpoint["heads"]["shared"]).cuda().eval()
    evidence = {}
    with torch.inference_mode():
        for category in head.TRAINABLE_CATEGORIES:
            selected = np.flatnonzero(features.categories == category)
            for start in range(0, len(selected), 16):
                ix = selected[start:start + 16]
                video = head._normalized_feature_tensor(features.video[ix], device="cuda", imu_encoder=features.imu_encoder)
                text = head._normalized_feature_tensor(features.text[ix], device="cuda")
                vjepa = head._normalized_feature_tensor(features.vjepa_video[ix], device="cuda")
                mask = torch.as_tensor(features.modality_mask[ix], device="cuda").bool()
                if category == "multi":
                    option, count = model.forward_multi(video, text, mask, vjepa_video=vjepa)
                    option_t, count_t = temperature_pair(model.multi_calibration)
                    scores = head._multi_set_log_probabilities(option / option_t, count / count_t)
                    batch = [{"parent_calibrated_opt": (option[j]/option_t).cpu().numpy(), "parent_set_scores": scores[j].cpu().numpy()} for j in range(len(ix))]
                elif category == "sequence":
                    windows = model.forward_sequence(video, text, mask, vjepa_video=vjepa)
                    scores = sequence_ctc_permutation_scores(windows)
                    batch = [{"parent_perm_scores": scores[j].cpu().numpy()} for j in range(len(ix))]
                else:
                    logits = model.forward_classification(category, video, text, mask, vjepa_video=vjepa)
                    logits = logits.masked_fill(~torch.as_tensor(features.option_mask[ix], device="cuda"), -torch.inf)
                    logprobs = logits.log_softmax(-1)
                    batch = [{"parent_logits": logprobs[j].cpu().numpy(), "parent_probs": logprobs[j].exp().cpu().numpy()} for j in range(len(ix))]
                for index, item in zip(ix, batch, strict=True): evidence[str(features.qa_ids[index])] = item
    test = pd.read_csv(PROJECT / "data/raw/Testing/test_qa.csv").set_index("qa_id")
    sample = pd.read_csv(next((PROJECT / "data/raw").rglob("sample_submission.csv")))
    adjusted = ClipGraphReranker(test, evidence).rerank(lam=best["lambda"])
    predictions = {q: decode(test.at[q, "category"], ev["prediction"]) for q, ev in adjusted.items()}
    frame = build_submission(test.reset_index(), sample, predictions)
    errors = validate_frame(frame, test.reset_index(), sample)
    if errors: raise RuntimeError("Invalid submission: " + "; ".join(errors))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUTPUT, index=False)
    provenance = {"status":"complete", "rows":len(frame), "lambda_selection":grid, "selected_lambda":best, "checkpoint":str(checkpoint_path), "checkpoint_sha256":sha256_file(checkpoint_path), "test_features_sha256":sha256_file(TEST_FEATURES), "csv":str(OUTPUT), "csv_sha256":sha256_file(OUTPUT)}
    (MODEL_ROOT / "clip_graph_submission.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__": main()
