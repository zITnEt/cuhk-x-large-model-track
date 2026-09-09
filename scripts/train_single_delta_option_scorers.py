"""One fresh Trial-36 full-data refit, with resumable state and no selection."""

# ruff: noqa: E402 -- select this worktree before importing the installed package
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

# Always import this child worktree, even when using the parent's virtualenv.
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import holdout_streaming as streaming

from cuhkx import stage2_head as stage
from cuhkx.hierarchical_cv_search import source_hashes, summarize_predictions
from cuhkx.joint_multi import set_metrics
from cuhkx.limu_search import atomic_checkpoint, atomic_json, sha256_file

PARENT_SHA = "84cd8c800f8672c81fd245e6d34edba2526e4441"
BRANCH = "experiment/single-delta-option-scorers"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT, text=True).strip()


def parameter_counts(dropout):
    source = git("show", f"{PARENT_SHA}:src/cuhkx/hierarchical_head.py")
    namespace = {"__name__": "cuhkx._parent_head", "__package__": "cuhkx"}
    exec(compile(source, "parent_hierarchical_head.py", "exec"), namespace)
    old = namespace["SharedCategoryMISTHead"](512, 6, dropout=dropout)
    new = stage.SharedCategoryMISTHead(512, 6, dropout=dropout)

    def count(module):
        return sum(p.numel() for p in module.parameters() if p.requires_grad)

    # Prove every non-Multi parameter name and shape is preserved.
    def shapes(model):
        return {
            k: tuple(p.shape) for k, p in model.named_parameters() if not k.startswith("multi_") and not k.startswith("classification_scorers")
        }

    assert shapes(old) == shapes(new)
    return {
        "total_before": count(old),
        "total_after": count(new),
        "old_cardinality": sum(
            count(x)
            for x in (old.multi_evidence_norm, old.multi_cardinality_phi, old.multi_cardinality_rho)
        ),
        "new_cardinality": count(new.multi_cardinality_rho),
        "option_scorer": count(new.multi_option_scorer),
        "multi_total": count(new.multi_cardinality_rho) + count(new.multi_option_scorer),
        "reduction": count(old) - count(new),
    }


def prepare(data_project, output):
    campaign = data_project / "artifacts/models/format31_holdout_20260907"
    path = campaign / "manifest.json"
    manifest = json.loads(path.read_text())
    trial = next(t for t in manifest["trials"] if t["id"] == 36)
    result_path = campaign / trial["worker"] / "trial_36/result.json"
    result = json.loads(result_path.read_text())
    assert result["trial"] == trial and result["epochs_completed"] == manifest["epochs"]
    assert result["manifest_sha256"] == sha256_file(path)
    manifest["final_epochs"] = 150
    assert manifest["final_epochs"] == 150
    features = data_project / "artifacts/features/stage2_train_hierarchical_aux12_v2.npz"
    print("Verifying original feature archive SHA256...", flush=True)
    assert sha256_file(features) == manifest["features_sha256"]
    with np.load(features, allow_pickle=False) as archive:
        ids, categories = archive["qa_ids"], archive["categories"]
        assert len(ids) == len(set(ids)) == 4087
        original_ids = manifest["split"]["training_qa_ids"] + manifest["split"]["validation_qa_ids"]
        assert set(ids) == set(original_ids)
        assert all(str(a) for a in archive["answers"])
    assert git("branch", "--show-current") == BRANCH
    config = {
        "parent_branch": "experiment/shared-retrieval-pairwise-multi-mlp",
        "parent_sha": PARENT_SHA,
        "branch": BRANCH,
        "selected_trial": trial,
        "epochs": manifest["final_epochs"],
        "batch_size": manifest["batch_size"],
        "seed": manifest["seed"],
        "optimizer": {
            "name": "AdamW",
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "amsgrad": False,
            "maximize": False,
        },
        "scheduler": None,
        "learning_rates": "constant",
        "gradient_clip_max_norm": 1.0,
        "precision": "float32",
        "sequence_decoder": "ctc",
        "rdrop_weight": None,
        "action_change_weight": 0.0,
        "calibration": None,
        "initialization": "fresh",
        "model_selection": None,
        "models": 1,
        "training_questions": len(ids),
        "validation_questions": 0,
        "category_counts": dict(Counter(str(c) for c in categories)),
        "features": str(features),
        "features_sha256": manifest["features_sha256"],
        "campaign_manifest_sha256": sha256_file(path),
        "trial_result_sha256": sha256_file(result_path),
        "parameters": parameter_counts(trial["hyperparameters"]["dropout"]),
        "output": str(output),
        "source_sha256": source_hashes(),
        "runner_sha256": sha256_file(Path(__file__)),
        "streaming_adapter_sha256": sha256_file(Path(streaming.__file__)),
        "training_command": subprocess.list2cmdline(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--data-project",
                str(data_project),
                "--output",
                str(output),
                "--train",
            ]
        ),
    }
    output.mkdir(parents=True, exist_ok=True)
    preflight = output / "preflight.json"
    if preflight.exists() and json.loads(preflight.read_text()) != config:
        raise RuntimeError("Preflight differs; refusing to overwrite this experiment")
    atomic_json(preflight, config)
    print(json.dumps(config, indent=2), flush=True)
    return config, campaign, manifest


def install_readonly_cache(output, campaign, manifest):
    """Reuse verified campaign arrays without modifying or duplicating old artifacts."""
    cache = campaign / "streaming_cache" / manifest["features_sha256"]

    def raw_array(archive, name, destination):
        # Copy-on-write supports FeatureSet's row propagation without touching old files.
        source = cache / f"raw-{name}.npy"
        with archive.open(name + ".npy") as stream:
            version = np.lib.format.read_magic(stream)
            shape, _, _ = np.lib.format._read_array_header(stream, version)
        array = np.load(source, mmap_mode="c", allow_pickle=False).view(streaming.MappedArray)
        assert array.shape == shape and array.dtype == np.float32
        return array

    def normalized_bank(values, device, imu_encoder, original, unused_cache):
        identity = (
            f"{Path(values.filename).name}:{tuple(values.shape)}:{imu_encoder}:gpu-normalize-v1"
        )
        key = hashlib.sha256(identity.encode()).hexdigest()[:24]
        array = np.load(cache / f"normalized-{key}.npy", mmap_mode="r", allow_pickle=False)
        assert array.shape == values.shape and array.dtype == np.float32
        return streaming.FeatureBank(array, device)

    streaming.raw_array = raw_array
    streaming.normalized_bank = normalized_bank
    streaming.install_streaming(output, manifest)


def train(config, campaign, manifest):
    import msvcrt

    output = Path(config["output"])
    # A live OS file lock prevents duplicate launches; it releases after a crash.
    with (output / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        if git("status", "--porcelain"):
            raise RuntimeError("Commit the implementation in the clean child worktree first")
        config = {**config, "implementation_commit": git("rev-parse", "HEAD")}
        path = output / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise RuntimeError("Existing run provenance differs")
        atomic_json(path, config)
        if (output / "result.json").exists():
            print("This single run is already complete; no training launched.", flush=True)
            return
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        print("Implementation commit: " + config["implementation_commit"], flush=True)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
        torch.set_num_threads(4)
        torch.cuda.set_per_process_memory_fraction(0.65)
        install_readonly_cache(output, campaign, manifest)
        features = stage.FeatureSet.load(Path(config["features"]))
        validation = np.zeros(len(features.qa_ids), dtype=bool)
        assert len(features.qa_ids) == config["training_questions"]
        resume, final = output / "resume.pt", output / "final_150e.pt"
        state = None
        for candidate in (resume, output / "resume_previous.pt"):
            if not candidate.exists():
                continue
            try:
                state = torch.load(candidate, map_location="cpu", weights_only=True)
            except (OSError, RuntimeError, EOFError):
                continue
            assert state["provenance"] == config
            print(f"Resume checkpoint: {candidate}; epoch {state['epochs_trained']}", flush=True)
            break
        attempts_path = output / "attempts.json"
        attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else []
        if attempts and state is None and not final.exists():
            raise RuntimeError(
                "Prior training attempt has no checkpoint; refusing an epoch-zero restart"
            )
        attempts.append(
            {"pid": os.getpid(), "resume_epoch": state["epochs_trained"] if state else 0}
        )
        atomic_json(attempts_path, attempts)
        last = {}

        def after_epoch(progress):
            assert sum(r["rows"] for r in progress["training_statistics"].values()) == 4087
            assert progress["validation_report"] == {}
            # The established optimizer has constant rates and no scheduler to restore.
            progress.update(provenance=config, scheduler_state=None)
            if resume.exists():
                previous = output / "resume_previous.pt"
                temporary = previous.with_suffix(".pt.tmp")
                shutil.copyfile(resume, temporary)
                temporary.replace(previous)
            atomic_checkpoint(resume, progress)
            last.update(
                {
                    "status": "training",
                    "epoch": progress["epochs_trained"],
                    "training_questions": 4087,
                    "validation_questions": 0,
                    "train_eval_report": progress["train_eval_report"],
                    "training_statistics": progress["training_statistics"],
                    "epoch_seconds": progress["epoch_seconds"],
                    "learning_rates": progress["learning_rates"],
                    "cuda_peak_allocated_bytes": progress["cuda_peak_allocated_bytes"],
                }
            )
            atomic_json(output / "progress.json", last)
            with (output / "history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(last) + "\n")
            print(
                json.dumps(
                    {
                        "epoch": last["epoch"],
                        "seconds": last["epoch_seconds"],
                        "multi": last["train_eval_report"]["multi"]["multi_metrics"],
                    }
                ),
                flush=True,
            )

        torch.manual_seed(config["seed"])
        if not final.exists():
            heads, report = stage._fit_shared_categories(
                features,
                validation,
                epochs=config["epochs"],
                hyperparameters=config["selected_trial"]["hyperparameters"],
                batch_size=config["batch_size"],
                sequence_decoder="ctc",
                training_statistics=True,
                train_on_all_data=True,
                resume_state=state,
                epoch_callback=after_epoch,
            )
            assert not report and heads["shared"]["epochs_trained"] == 150
            atomic_checkpoint(
                final,
                {
                    "format_version": stage.HEAD_FORMAT_VERSION,
                    "dimension": 512,
                    "modalities": list(features.modalities),
                    "imu_encoder": features.imu_encoder,
                    "imu_contract": features.imu_contract,
                    "skeleton_encoder": features.skeleton_encoder,
                    "skeleton_contract": features.skeleton_contract,
                    "default_windows": 64,
                    "temporal_windows": 64,
                    "heads": heads,
                    "report": {},
                    "provenance": config,
                    "train_eval_report": last.get("train_eval_report"),
                },
            )
        else:
            checkpoint = torch.load(final, map_location="cpu", weights_only=True)
            assert checkpoint["provenance"] == config
            heads = checkpoint["heads"]
        del state
        torch.cuda.empty_cache()
        stage._write_prediction_diagnostics(
            features, (validation,), [heads], config["selected_trial"]["hyperparameters"], final
        )
        predictions = stage._prediction_diagnostic_paths(final)["predictions"]
        stats = summarize_predictions(predictions)
        assert "validation" not in stats and stats["train"]["rows"] == 4087
        rows = [json.loads(line) for line in predictions.read_text().splitlines()]
        rows_multi = [r for r in rows if r["category"] == "multi"]
        multi = set_metrics(
            stage._multi_target_indices(np.array([r["predicted_answer"] for r in rows_multi])),
            stage._multi_target_indices(np.array([r["correct_answer"] for r in rows_multi])),
        )
        
        # Calculate delta diagnostics
        delta_diagnostics = {}
        model = stage.SharedCategoryMISTHead(**heads["shared"]["architecture"])
        model.load_state_dict(heads["shared"]["state_dict"])
        model = model.eval().cuda()
        
        with torch.inference_mode():
            for category in ["single", "emotion", "combination", "object_interaction"]:
                indices = np.where(features.categories == category)[0]
                if len(indices) == 0:
                    continue
                
                cat_initial_norm = []
                cat_final_norm = []
                cat_delta_norm = []
                cat_ratio = []
                cat_cos_sim = []
                cat_correct_delta = []
                cat_incorrect_delta = []
                
                for start in range(0, len(indices), 16):
                    batch = indices[start : start + 16]
                    batch_v = torch.from_numpy(features.video[batch]).cuda()
                    batch_t = torch.from_numpy(features.text[batch]).cuda()
                    batch_m = torch.from_numpy(features.modality_mask[batch]).cuda()
                    batch_vj = torch.from_numpy(features.vjepa_video[batch]).cuda() if features.vjepa_video is not None else None
                    
                    logits, diag = model.forward_classification(
                        category, batch_v, batch_t, batch_m, vjepa_video=batch_vj, return_diagnostics=True
                    )
                    
                    answers = np.argmax(features.targets[batch], axis=1)
                    
                    for i, ans in enumerate(answers):
                        n_init = torch.linalg.norm(diag["q_initial_norm"][i], dim=-1)
                        n_final = torch.linalg.norm(diag["q_final"][i], dim=-1)
                        n_delta = torch.linalg.norm(diag["delta_q"][i], dim=-1)
                        c_sim = torch.nn.functional.cosine_similarity(diag["q_initial_norm"][i], diag["q_final"][i], dim=-1)
                        
                        cat_initial_norm.append(n_init.mean().item())
                        cat_final_norm.append(n_final.mean().item())
                        cat_delta_norm.append(n_delta.mean().item())
                        cat_ratio.append((n_delta.mean() / n_final.mean().clamp_min(1e-8)).item())
                        cat_cos_sim.append(c_sim.mean().item())
                        
                        cat_correct_delta.append(n_delta[ans].item())
                        
                        incorrect_mask = torch.ones(4, dtype=torch.bool)
                        incorrect_mask[ans] = False
                        cat_incorrect_delta.append(n_delta[incorrect_mask].mean().item())
                        
                delta_diagnostics[category] = {
                    "mean_q_initial_norm": float(np.mean(cat_initial_norm)),
                    "mean_q_final_norm": float(np.mean(cat_final_norm)),
                    "mean_delta_q_norm": float(np.mean(cat_delta_norm)),
                    "mean_ratio_delta_final": float(np.mean(cat_ratio)),
                    "mean_cosine_similarity": float(np.mean(cat_cos_sim)),
                    "mean_correct_delta_norm": float(np.mean(cat_correct_delta)),
                    "mean_incorrect_delta_norm": float(np.mean(cat_incorrect_delta)),
                }
                
        atomic_json(output / "delta_diagnostics.json", delta_diagnostics)
        
        atomic_json(output / "training_statistics.json", stats)
        atomic_json(output / "multi_training_metrics.json", multi)
        atomic_json(
            output / "result.json",
            {
                "status": "complete",
                "epochs": 150,
                "checkpoint": str(final),
                "checkpoint_sha256": sha256_file(final),
                "resume_checkpoint": str(resume),
                "attempts": attempts,
                "multi_training_metrics": multi,
                "delta_diagnostics": delta_diagnostics,
                "metrics_scope": "training data only; not an estimate of generalization",
                "implementation_commit": config["implementation_commit"],
            },
        )
        atomic_json(output / "progress.json", {"status": "complete", "epoch": 150})
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-project", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    config, campaign, manifest = prepare(args.data_project.resolve(), args.output.resolve())
    if args.train:
        train(config, campaign, manifest)


if __name__ == "__main__":
    main()
