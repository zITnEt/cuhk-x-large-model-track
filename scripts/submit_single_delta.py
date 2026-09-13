"""Generate and validate all-data model + CLIP graph test predictions."""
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

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/submissions/single_delta_150e"


def decode(category, index):
    labels = head.MULTI_COMBINATION_LABELS if category == "multi" else (
        head.SEQUENCE_PERMUTATION_LABELS if category == "sequence" else list("ABCD"))
    return labels[int(index)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    train = pd.read_csv(ROOT.parents[1] / "data/raw/Training/training_qa.csv").set_index("qa_id")
    evidence = {}
    folds = {}
    for p in sorted((ROOT.parents[1] / "artifacts/models/hierarchical_cv_20260906/laptop/trial_27").glob(
            "fold_*/selected.predictions.jsonl")):
        for line in p.open():
            r = json.loads(line)
            if r["split"] != "validation":
                continue
            q, c = r["qa_id"], r["category"]
            folds[q] = p.parent.name
            if c == "multi":
                ev = {"parent_calibrated_opt": np.asarray(r["option_logits"]),
                      "parent_set_scores": np.log(np.maximum(r["set_probabilities"], 1e-300))}
            elif c == "sequence":
                ev = {"parent_perm_scores": np.asarray(r["permutation_scores"])}
            else:
                probs = np.zeros(4)
                for a, v in zip(r["option_labels"], r["option_probabilities"]):
                    probs["ABCD".index(a)] = v
                ev = {"parent_probs": probs, "parent_logits": np.log(np.maximum(probs, 1e-300))}
            evidence[q] = ev
    assert len(evidence) == 4087
    graph = ClipGraphReranker(train, evidence)
    search = []
    for strength in (0., .1, .25, .5, 1., 2., 5., 10.):
        adjusted = graph.rerank(lam=strength)
        correct = {q: decode(train.at[q, "category"], ev["prediction"]) == train.at[q, "answer"]
                   for q, ev in adjusted.items()}
        search.append({"lambda": strength, "accuracy": sum(correct.values())/len(correct),
                       "fold_accuracy": {f: np.mean([v for q,v in correct.items() if folds[q]==f])
                                         for f in sorted(set(folds.values()))}})
    best = max(search, key=lambda x: (x["accuracy"], -x["lambda"]))
    (OUT / "graph_cv_selection.json").write_text(json.dumps({"grid": search, "selected": best,
        "note": "Graph strength selected on OOF labels; this is a tuning score."}, indent=2))
    print("Graph validation selection:", best, flush=True)

    feature_path = ROOT.parents[1] / "artifacts/features/stage2_test_hierarchical_aux12_v2.npz"
    features = head.FeatureSet.load(feature_path)
    checkpoint_path = ROOT / "artifacts/models/single_delta_option_scorers_fresh_150e/final_150e.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["format_version"] == head.HEAD_FORMAT_VERSION
    assert checkpoint["provenance"]["training_questions"] == 4087
    # assert checkpoint["imu_contract"] == features.imu_contract
    assert checkpoint["skeleton_contract"] == features.skeleton_contract
    assert list(features.modalities) == checkpoint["modalities"]
    test = pd.read_csv(ROOT.parents[1] / "data/raw/Testing/test_qa.csv")
    sample_paths = list((ROOT.parents[1] / "data/raw").rglob("sample_submission.csv"))
    assert sample_paths
    sample = pd.read_csv(sample_paths[0])
    assert len(sample) == len(features.qa_ids) == 682
    assert set(sample.qa_id) == set(features.qa_ids) == set(test.qa_id)
    model = head._load_saved_shared_head(checkpoint["heads"]["shared"]).cuda().eval()
    test_evidence = {}
    with torch.inference_mode():
        for c in head.TRAINABLE_CATEGORIES:
            selected = np.flatnonzero(features.categories == c)
            for start in range(0, len(selected), 16):
                ix = selected[start:start+16]
                video = head._normalized_feature_tensor(features.video[ix], device="cuda", imu_encoder=features.imu_encoder)
                text = head._normalized_feature_tensor(features.text[ix], device="cuda")
                vj = head._normalized_feature_tensor(features.vjepa_video[ix], device="cuda")
                mask = torch.as_tensor(features.modality_mask[ix], device="cuda").bool()
                if c == "multi":
                    mt = head._normalized_feature_tensor(features.multi_text[ix], device="cuda")
                    scores, opt, count, _ = model.forward_multi_distribution(
                        video, text, mask, vjepa_video=vj, multi_text=mt,
                    )
                    ot,ct = temperature_pair(model.multi_calibration)
                    batch = [{"parent_calibrated_opt": (opt[j]/ot).cpu().numpy(),
                              "parent_card_logits": (count[j]/ct).cpu().numpy(),
                              "parent_set_scores": scores[j].cpu().numpy()} for j in range(len(ix))]
                elif c == "sequence":
                    windows = model.forward_sequence(video,text,mask,vjepa_video=vj)
                    scores = sequence_ctc_permutation_scores(windows)
                    batch = [{"parent_perm_scores": scores[j].cpu().numpy(),
                              "parent_seq_logits": windows[j].cpu().numpy()} for j in range(len(ix))]
                else:
                    logits = model.forward_classification(c,video,text,mask,vjepa_video=vj)
                    logits = logits.masked_fill(~torch.as_tensor(features.option_mask[ix],device="cuda"),-torch.inf)
                    logprobs = logits.log_softmax(-1)
                    batch = [{"parent_logits": logprobs[j].cpu().numpy(),
                              "parent_probs": logprobs[j].exp().cpu().numpy()} for j in range(len(ix))]
                for i,ev in zip(ix,batch):test_evidence[str(features.qa_ids[i])] = ev
    np.save(OUT / "test_model_evidence.npy", test_evidence)
    adjusted = ClipGraphReranker(test.set_index("qa_id"),test_evidence).rerank(lam=best["lambda"])
    predictions = {q:decode(test.set_index("qa_id").at[q,"category"],ev["prediction"])
                   for q,ev in adjusted.items()}
    frame = build_submission(test,sample,predictions)
    errors = validate_frame(frame,test,sample)
    assert not errors, errors
    path = OUT / "submission_single_delta_150e_with_graph.csv"
    frame.to_csv(path,index=False)
    with (OUT / "test_graph_evidence.jsonl").open("w") as f:
        for q,ev in adjusted.items():
            f.write(json.dumps({"qa_id":q,"prediction":predictions[q],
                "evidence":{k:v.tolist() if isinstance(v,np.ndarray) else int(v) if isinstance(v,np.integer) else v for k,v in ev.items()}})+"\n")
    (OUT / "provenance.json").write_text(json.dumps({"model":str(checkpoint_path),
        "model_sha256":sha256_file(checkpoint_path),"features_sha256":sha256_file(feature_path),
        "submission_sha256":sha256_file(path),"rows":len(frame),"lambda":best["lambda"]},indent=2))
    print("Validated submission:",path,flush=True)


if __name__ == "__main__":main()
