from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit, softmax

from cuhkx import stage2_head as head
from cuhkx.clip_graph import ClipGraphReranker
from cuhkx.multi_calibration import temperature_pair
from cuhkx.sequence_ctc import sequence_ctc_permutation_scores
from cuhkx.submission import build_submission, validate_frame

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parents[1]
OUT = ROOT / "artifacts/submissions/usdrl_clip_graph"


def decode(category, index):
    labels = (
        head.MULTI_COMBINATION_LABELS
        if category == "multi"
        else (head.SEQUENCE_PERMUTATION_LABELS if category == "sequence" else list("ABCD"))
    )
    return labels[int(index)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)

    feature_path = ROOT / "artifacts/features/stage2_test_usdrl.npz"
    features = head.FeatureSet.load(feature_path)

    test = pd.read_csv(BASE / "data/raw/Testing/test_qa.csv")
    sample = pd.read_csv(list((BASE / "data/raw").rglob("sample_submission.csv"))[0])

    accumulated_evidence = {str(qa): {} for qa in features.qa_ids}

    for fold in range(1, 6):
        checkpoint_path = ROOT / f"artifacts/models/usdrl_cv_5fold_200e/fold_{fold}/best_model.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = head._load_saved_shared_head(checkpoint["heads"]["shared"]).cuda().eval()

        with torch.inference_mode():
            for c in head.TRAINABLE_CATEGORIES:
                selected = np.flatnonzero(features.categories == c)
                for start in range(0, len(selected), 16):
                    ix = selected[start : start + 16]
                    video = head._normalized_feature_tensor(
                        features.video[ix], device="cuda", imu_encoder=features.imu_encoder
                    )
                    text = head._normalized_feature_tensor(features.text[ix], device="cuda")
                    vj = head._normalized_feature_tensor(features.vjepa_video[ix], device="cuda")
                    mask = torch.as_tensor(features.modality_mask[ix], device="cuda").bool()
                    sk = torch.as_tensor(features.skeleton_video[ix], device="cuda").float()

                    if c == "multi":
                        opt, count = model.forward_multi(
                            video, text, mask, vjepa_video=vj, skeleton_video=sk
                        )
                        ot, ct = temperature_pair(model.multi_calibration)
                        scores = head._multi_set_log_probabilities(opt / ot, count / ct)

                        opt_np = (opt / ot).cpu().numpy()
                        count_np = (count / ct).cpu().numpy()

                        for j, idx in enumerate(ix):
                            qa = str(features.qa_ids[idx])
                            prob = np.exp(scores[j].cpu().numpy())

                            if "set_prob" not in accumulated_evidence[qa]:
                                accumulated_evidence[qa]["set_prob"] = prob
                                accumulated_evidence[qa]["opt_prob"] = expit(opt_np[j])
                                accumulated_evidence[qa]["count_prob"] = softmax(count_np[j])
                            else:
                                accumulated_evidence[qa]["set_prob"] += prob
                                accumulated_evidence[qa]["opt_prob"] += expit(opt_np[j])
                                accumulated_evidence[qa]["count_prob"] += softmax(count_np[j])

                    elif c == "sequence":
                        windows = model.forward_sequence(
                            video, text, mask, vjepa_video=vj, skeleton_video=sk
                        )
                        scores = sequence_ctc_permutation_scores(windows)

                        win_np = windows.cpu().numpy()

                        for j, idx in enumerate(ix):
                            qa = str(features.qa_ids[idx])
                            prob = np.exp(scores[j].cpu().numpy())

                            if "seq_prob" not in accumulated_evidence[qa]:
                                accumulated_evidence[qa]["seq_prob"] = prob
                                accumulated_evidence[qa]["win_prob"] = softmax(win_np[j], axis=-1)
                            else:
                                accumulated_evidence[qa]["seq_prob"] += prob
                                accumulated_evidence[qa]["win_prob"] += softmax(win_np[j], axis=-1)
                    else:
                        logits = model.forward_classification(
                            c, video, text, mask, vjepa_video=vj, skeleton_video=sk
                        )
                        logits = logits.masked_fill(
                            ~torch.as_tensor(features.option_mask[ix], device="cuda"), -torch.inf
                        )
                        probs = logits.log_softmax(-1).exp().cpu().numpy()
                        for j, idx in enumerate(ix):
                            qa = str(features.qa_ids[idx])
                            if "probs" not in accumulated_evidence[qa]:
                                accumulated_evidence[qa]["probs"] = probs[j]
                            else:
                                accumulated_evidence[qa]["probs"] += probs[j]

    # Average and finalize evidence format
    final_evidence = {}
    for qa, accum in accumulated_evidence.items():
        if "set_prob" in accum:
            avg_prob = accum["set_prob"] / 5.0
            avg_opt_prob = accum["opt_prob"] / 5.0
            avg_count_prob = accum["count_prob"] / 5.0

            final_evidence[qa] = {
                "parent_set_scores": np.log(np.maximum(avg_prob.astype(np.float64), 1e-300)),
                "parent_calibrated_opt": np.clip(
                    logit(np.clip(avg_opt_prob, 1e-15, 1 - 1e-15)), -100, 100
                ),
                "parent_card_logits": np.log(np.maximum(avg_count_prob.astype(np.float64), 1e-300)),
                "prediction": int(np.argmax(avg_prob)),
            }
        elif "seq_prob" in accum:
            avg_prob = accum["seq_prob"] / 5.0
            avg_win_prob = accum["win_prob"] / 5.0

            final_evidence[qa] = {
                "parent_perm_scores": np.log(np.maximum(avg_prob.astype(np.float64), 1e-300)),
                "parent_seq_logits": np.log(np.maximum(avg_win_prob.astype(np.float64), 1e-300)),
                "prediction": int(np.argmax(avg_prob)),
            }
        elif "probs" in accum:
            avg_prob = accum["probs"] / 5.0
            final_evidence[qa] = {
                "parent_probs": avg_prob,
                "parent_logits": np.log(np.maximum(avg_prob.astype(np.float64), 1e-300)),
                "prediction": int(np.argmax(avg_prob)),
            }

    predictions_no_cg = {
        q: decode(test.set_index("qa_id").at[q, "category"], ev["prediction"])
        for q, ev in final_evidence.items()
    }
    frame_no_cg = build_submission(test, sample, predictions_no_cg)
    errors = validate_frame(frame_no_cg, test, sample)
    if errors:
        raise ValueError("Invalid no-graph submission: " + "; ".join(errors))
    path_no_cg = OUT / "test_no_clip_graph.csv"
    frame_no_cg.to_csv(path_no_cg, index=False)
    print(f"Saved {path_no_cg}", flush=True)

    adjusted = ClipGraphReranker(test.set_index("qa_id"), final_evidence).rerank(lam=1.0)
    predictions_cg = {
        q: decode(test.set_index("qa_id").at[q, "category"], ev["prediction"])
        for q, ev in adjusted.items()
    }
    frame_cg = build_submission(test, sample, predictions_cg)
    errors = validate_frame(frame_cg, test, sample)
    if errors:
        raise ValueError("Invalid Clip Graph submission: " + "; ".join(errors))
    path_cg = OUT / "test.csv"
    frame_cg.to_csv(path_cg, index=False)
    print(f"Saved {path_cg}", flush=True)


if __name__ == "__main__":
    main()
