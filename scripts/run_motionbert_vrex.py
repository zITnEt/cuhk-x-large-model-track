"""Local fixed-split 50x100 search, fresh 200-epoch refit and local submission.

Run prepare, extract, preflight, then run. Preflight requires passing test evidence.
All mutations and training outputs are confined to the selected artifact directory.
"""

# ruff: noqa: E402 -- select child worktree before importing installed package
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import subprocess
import sys
import traceback
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np
import pandas as pd
import torch

from cuhkx import stage2_head as stage
from cuhkx.data import discover_dataset, load_tables
from cuhkx.holdout_search import sample_trials
from cuhkx.limu_search import atomic_checkpoint, atomic_json
from cuhkx.motionbert import ENCODER, download_checkpoint, load_encoder, sha256
from cuhkx.motionbert_diagnostics import (
    detailed_predictions,
    emotion_details,
    gzip_jsonl,
    subject_probe,
)
from cuhkx.motionbert_features import atomic_npz, contract, encode_recording
from cuhkx.motionbert_runtime import install_for, load_features
from cuhkx.sensors import sensor_unit_path
from cuhkx.submission import build_submission, validate_frame

BRANCH = "codex/joint-set-cardinality-motionbert"
SPACE = {
    "classification_learning_rate": {"distribution": "log_uniform", "range": [3e-5, 3e-4]},
    "multi_learning_rate": {"distribution": "log_uniform", "range": [1e-4, 1e-3]},
    "sequence_learning_rate": {"distribution": "log_uniform", "range": [1e-4, 1e-3]},
    "weight_decay": {"distribution": "log_uniform", "range": [1e-4, 0.05]},
    "dropout": {"distribution": "uniform", "range": [0.05, 0.3]},
    "modality_dropout": {"distribution": "uniform", "range": [0.05, 0.3]},
    "sequence_pairwise_loss_weight": {"fixed": 0.1},
    "lambda_vrex": {"distribution": "log_uniform", "range": [1e-3, 10.0]},
    "vrex_warmup_fraction": {"distribution": "choice", "values": [0.0, 0.1, 0.2, 0.3]},
    "batch_size": {"fixed": 16},
    "optimizer": {"fixed": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8},
    "scheduler": {"fixed": None, "learning_rates": "constant as parent"},
    "sequence_decoder": {"fixed": "ctc"},
    "gradient_clip": {"fixed": 1.0},
    "sequence_match_temperature": {"fixed": 1.0},
    "sequence_drop_percentile": {"fixed": 30.0},
    "sequence_drop_dtw_temperature": {"fixed": 0.1},
    "sequence_cluster_temperature": {"fixed": 0.1},
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT, text=True).strip()


def source_hashes():
    paths = list((PROJECT / "src").rglob("*.py")) + list((PROJECT / "scripts").glob("*.py"))
    return {p.relative_to(PROJECT).as_posix(): sha256(p) for p in sorted(paths)}


def timestamp():
    return datetime.now(UTC).isoformat()


def prepare(args):
    if git("branch", "--show-current") != BRANCH:
        raise RuntimeError("Wrong branch")
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = discover_dataset(args.data_root)
    train, _, _ = load_tables(dataset)
    base = args.data_project / "artifacts/models/format31_holdout_20260907/manifest.json"
    original = json.loads(base.read_text())
    validation_ids = set(original["split"]["validation_qa_ids"])
    validation = train.qa_id.isin(validation_ids).to_numpy()
    subjects = np.array([stage.subject_from_path(p) for p in train.path])
    assert (int((~validation).sum()), int(validation.sum())) == (3270, 817)
    assert set(subjects[validation]) == {"user1", "user20", "user5", "user7"}
    assert not set(subjects[validation]) & set(subjects[~validation])
    manifest = train[["qa_id", "category", "answer", "path"]].copy()
    manifest.columns = ["example_id", "category", "label", "source_video_path"]
    manifest["subject_id"] = subjects
    manifest["split"] = np.where(validation, "val", "train")
    split_path = args.output / "split_manifest.csv"
    body = manifest.to_csv(index=False)
    if split_path.exists() and split_path.read_text() != body:
        raise ValueError("Existing split manifest differs")
    split_path.write_text(body)
    counts = {}
    for subject in sorted(set(subjects)):
        selected = train[subjects == subject]
        emotions = selected[selected.category == "emotion"]
        counts[subject] = dict(
            questions=len(selected),
            emotion_questions=len(emotions),
            split="val" if subject in set(subjects[validation]) else "train",
            emotion_classes=dict(Counter(str(row[row.answer]) for _, row in emotions.iterrows())),
            categories=dict(Counter(selected.category)),
        )
    atomic_json(args.output / "subject_counts.json", counts)
    rng = np.random.default_rng(20260908)
    trials = sample_trials(seed=20260908)
    for index, trial in enumerate(trials):
        trial.update(id=index, worker="local")
        trial["hyperparameters"].update(
            lambda_vrex=float(10 ** rng.uniform(-3, 1)),
            vrex_warmup_fraction=float(rng.choice([0.0, 0.1, 0.2, 0.3])),
        )
    config = dict(
        branch=BRANCH,
        parent_commit="ca6bd62",
        encoder=ENCODER,
        trials=trials,
        search_space=SPACE,
        model_seed=42,
        sampler_seed=20260908,
        epochs=100,
        final_epochs=200,
        batch_size=16,
        validation_subjects=sorted(set(subjects[validation])),
        split_sha256=sha256(split_path),
        dataset_root=str(dataset.root),
        data_project=str(args.data_project),
        output=str(args.output),
        baseline_features_sha256=original["features_sha256"],
        epoch_selection="parent: validation exact accuracy, then macro accuracy",
        trial_selection="parent: validation exact accuracy, lower NLL, lower trial ID",
        parent_skeleton="handcrafted (encoder metadata absent in actual archive)",
        final_initialization="fresh; selected hyperparameters only",
        final_selection=None,
    )
    path = args.output / "experiment.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Existing experiment differs; refusing mutation")
    atomic_json(path, config)
    atomic_json(args.output / "search_space.json", SPACE)
    print(json.dumps(SPACE, indent=2), flush=True)
    return config


def extract(args):
    model_path = download_checkpoint(args.output / "motionbert/checkpoint/latest_epoch.bin")
    model_contract = contract(model_path)
    model = load_encoder(model_path, "cuda")
    dataset = discover_dataset(args.data_root)
    sensor_root = dataset.root / "sensors/LMT_(IMU,Radar,Skeleton)"
    atomic_json(args.output / "motionbert/cache_manifest.json", model_contract)
    for split in ("train", "test"):
        source = args.data_project / f"artifacts/features/stage2_{split}_hierarchical_aux12_v2.npz"
        with np.load(source, allow_pickle=False) as archive:
            paths, ids = archive["paths"].astype(str), archive["qa_ids"].astype(str)
        unique = sorted(set(paths))
        motion = np.zeros((len(ids), 64, 512), np.float32)
        depth = np.zeros((len(ids), 64, 68), np.float32)
        valid = np.zeros((len(ids), 64), bool)
        records = []
        for index, path in enumerate(unique):
            import hashlib

            key = hashlib.sha256(f"{split}:{path}".encode()).hexdigest()
            cache = args.output / "motionbert/cache" / f"{key}.npz"
            m, z, v, stats = encode_recording(
                model, sensor_unit_path(sensor_root, path, split), cache, model_contract, "cuda"
            )
            selected = paths == path
            motion[selected], depth[selected], valid[selected] = m, z, v
            records.append(dict(recording_id=path, cache=str(cache), **stats))
            if index % 20 == 0 or index == len(unique) - 1:
                atomic_json(
                    args.output / "progress.json",
                    dict(
                        phase="extract",
                        split=split,
                        completed=index + 1,
                        total=len(unique),
                        updated_at=timestamp(),
                        pid=os.getpid(),
                    ),
                )
                print(f"Extraction {split}: {index + 1}/{len(unique)}", flush=True)
        atomic_npz(
            args.output / f"motionbert/{split}_features.npz",
            motion=motion,
            depth=depth,
            valid=valid,
            qa_ids=ids,
            encoder=np.asarray(ENCODER),
            contract=np.asarray(json.dumps(model_contract, sort_keys=True)),
        )
        observed = motion[valid]
        zobserved = depth[valid]
        atomic_json(
            args.output / f"motionbert/{split}_extraction_stats.json",
            dict(
                recordings=len(records),
                valid_recordings=sum(x["valid_bins"] > 0 for x in records),
                missing_recordings=sum(x["valid_bins"] == 0 for x in records),
                nan_count=int(np.isnan(motion).sum()),
                inf_count=int(np.isinf(motion).sum()),
                feature_mean=float(observed.mean()),
                feature_std=float(observed.std()),
                feature_norm_quantiles=np.quantile(
                    np.linalg.norm(observed, axis=-1), [0, 0.25, 0.5, 0.75, 1]
                ).tolist(),
                z_mean=float(zobserved.mean()),
                z_std=float(zobserved.std()),
                records=records,
                example_shapes=[list(motion.shape), list(depth.shape), list(valid.shape)],
            ),
        )
    del model
    gc.collect()
    torch.cuda.empty_cache()


def attach_labels(features, args, split="train"):
    tables = load_tables(discover_dataset(args.data_root))
    table = tables[0 if split == "train" else 1].set_index("qa_id").loc[features.qa_ids]
    return replace(features, choice_labels=table[list("ABCD")].to_numpy(str))


def parameter_report():
    torch.manual_seed(42)
    parent = stage.SharedCategoryMISTHead(512, 6, sequence_decoder="ctc")
    torch.manual_seed(42)
    model = stage.SharedCategoryMISTHead(512, 6, sequence_decoder="ctc", skeleton_encoder=ENCODER)

    def count(m):
        return sum(p.numel() for p in m.parameters())

    groups = dict(
        motionbert_projection=count(model.skeleton_projection),
        z_adapter=count(model.skeleton_z_adapter),
        query_decoder=count(model.query_decoder),
        multi_specific=sum(
            p.numel() for n, p in model.named_parameters() if n.startswith("multi_")
        ),
        sequence_specific=sum(
            p.numel() for n, p in model.named_parameters() if n.startswith("sequence_")
        ),
    )
    total = count(model)
    groups["other_trainable"] = total - sum(groups.values())
    groups.update(
        total_trainable=total,
        parent_trainable=count(parent),
        added_trainable=total - count(parent),
        motionbert_frozen=42466317,
        total_frozen=42466317,
        total_loaded_during_extraction_and_head=total + 42466317,
        total_loaded_during_cached_training=total,
    )
    return groups


def preflight(args):
    config = json.loads((args.output / "experiment.json").read_text())
    tests = json.loads((args.output / "tests.json").read_text())
    if not tests["passed"] or tests["source_sha256"] != source_hashes():
        raise ValueError("Tests missing, failed, or stale")
    if not tests.get("full_suite_passed", False):
        authorization = args.output / "test_gate_authorization.json"
        if not authorization.exists() or not json.loads(authorization.read_text()).get(
            "allow_verified_inherited_failures", False
        ):
            raise RuntimeError(
                "User required all tests to pass. Await explicit approval for the "
                "verified no-new-failures gate; do not silently waive inherited failures."
            )
    assert sha256(args.output / "split_manifest.csv") == config["split_sha256"]
    baseline = args.data_project / "artifacts/features/stage2_train_hierarchical_aux12_v2.npz"
    if sha256(baseline) != config["baseline_features_sha256"]:
        raise ValueError("Baseline feature archive identity differs")
    checkpoint = args.output / "motionbert/checkpoint/latest_epoch.bin"
    model = load_encoder(checkpoint)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    del model
    for split in ("train", "test"):
        with np.load(args.output / f"motionbert/{split}_features.npz") as a:
            assert str(a["encoder"].item()) == ENCODER
            assert json.loads(str(a["contract"].item())) == json.loads(
                json.dumps(contract(checkpoint))
            )
            assert np.isfinite(a["motion"]).all() and np.isfinite(a["depth"]).all()
            assert a["motion"].shape[1:] == (64, 512) and a["depth"].shape[1:] == (64, 68)
    report = parameter_report()
    atomic_json(args.output / "parameter_report.json", report)
    provenance = dict(
        source_sha256=source_hashes(),
        experiment_sha256=sha256(args.output / "experiment.json"),
        train_cache_sha256=sha256(args.output / "motionbert/train_features.npz"),
        test_cache_sha256=sha256(args.output / "motionbert/test_features.npz"),
        tests_sha256=sha256(args.output / "tests.json"),
        parameters=report,
    )
    atomic_json(args.output / "preflight.json", provenance)
    print(json.dumps(report, indent=2), flush=True)


def aggregate(report):
    if not report:
        return dict(exact=None, macro=None, loss=None)
    count = sum(r["validation_rows"] for r in report.values())
    return dict(
        exact=sum(r["validation_rows"] * r["validation_exact_accuracy"] for r in report.values())
        / count,
        macro=float(np.mean([r["validation_exact_accuracy"] for r in report.values()])),
        loss=sum(r["validation_rows"] * r.get("evaluation_loss", 0) for r in report.values())
        / count,
    )


def run_trial(args, config, features, validation, trial, full=False):
    path = args.output / ("final_200" if full else f"trial_{trial['id']:03d}")
    path.mkdir(exist_ok=True)
    result_path = path / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())
    epochs = config["final_epochs"] if full else config["epochs"]
    provenance = dict(
        trial=trial,
        epochs=epochs,
        full_data=full,
        implementation_commit=git("rev-parse", "HEAD"),
        preflight_sha256=sha256(args.output / "preflight.json"),
        model_seed=config["model_seed"],
    )
    config_path = path / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != provenance:
        raise ValueError("Trial provenance differs")
    atomic_json(config_path, provenance)
    latest = path / "latest.pt"
    state = None
    for candidate in (latest, path / "latest_previous.pt"):
        if candidate.exists():
            try:
                state = torch.load(candidate, map_location="cpu", weights_only=True)
                if state["provenance"] != provenance:
                    raise ValueError("Resume provenance differs")
                break
            except (OSError, RuntimeError, EOFError):
                continue
    if state is None and (path / "epoch_metrics.jsonl").exists():
        raise RuntimeError("Completed epoch history but no valid resume checkpoint")
    # Retain per-epoch compressed Emotion records while keeping resume checkpoints compact.
    original_report = stage._shared_validation_report
    latest_details = {}

    def report(model, fs, chosen, video, text, mask, options, targets, hp, **kwargs):
        result = original_report(
            model, fs, chosen, video, text, mask, options, targets, hp, **kwargs
        )
        name = "validation" if not full and np.array_equal(chosen, validation) else "train"
        if chosen.any():
            rows, stats, _ = emotion_details(
                model, fs, chosen, video, text, mask, kwargs["vjepa_video"]
            )
            latest_details[name] = (rows, stats)
        return result

    stage._shared_validation_report = report

    def after_epoch(progress):
        epoch = progress["epochs_trained"]
        progress["provenance"] = provenance
        summary = {
            k: progress[k]
            for k in (
                "epochs_trained",
                "best_epoch",
                "best_score",
                "validation_score",
                "validation_report",
                "training_statistics",
                "train_eval_report",
                "epoch_seconds",
                "learning_rates",
                "cuda_peak_allocated_bytes",
                "vrex",
                "vrex_epoch",
            )
        }
        summary["epoch"] = epoch
        summary["updated_at"] = timestamp()
        summary["train"] = aggregate(progress["train_eval_report"])
        summary["validation"] = aggregate(progress["validation_report"])
        summary["emotion"] = {k: v[1] for k, v in latest_details.items()}
        for split, (rows, _) in latest_details.items():
            gzip_jsonl(path / "emotion_predictions" / f"{split}_{epoch:03d}.jsonl.gz", rows)
        for partition in (summary["validation_report"], summary["train_eval_report"]):
            for item in partition.values():
                item["total"] = item["validation_rows"]
                item["correct"] = round(item["total"] * item["validation_exact_accuracy"])
        for split in ("train", "validation"):
            reports = (
                summary["train_eval_report"] if split == "train" else summary["validation_report"]
            )
            summary["emotion"].setdefault(split, {})["accuracy"] = reports.get("emotion", {}).get(
                "validation_exact_accuracy"
            )
        if not full:
            summary["emotion_gap"] = (
                summary["emotion"]["train"]["accuracy"]
                - summary["emotion"]["validation"]["accuracy"]
            )
        # Crash-safe epoch history rewrite; removes duplicates when resuming previous checkpoint.
        history_path = path / "epoch_metrics.jsonl"
        history = (
            [json.loads(x) for x in history_path.read_text().splitlines()]
            if history_path.exists()
            else []
        )
        history = [x for x in history if x["epoch"] < epoch] + [summary]
        temporary = history_path.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(x) + "\n" for x in history))
        temporary.replace(history_path)
        saved = dict(
            decoder="shared_category_mist",
            architecture=progress["architecture"],
            state_dict=progress["model_state"],
            epochs_trained=epoch,
            skeleton_contract=features.skeleton_contract,
            hyperparameters=trial["hyperparameters"],
        )
        if progress["best_epoch"] == epoch and not full:
            atomic_checkpoint(path / "best.pt", saved)
        if epoch == epochs or (full and epoch % 20 == 0):
            atomic_checkpoint(path / f"epoch_{epoch:03d}.pt", saved)
        # Commit resumable state only after this epoch's metrics and model snapshots.
        if latest.exists():
            latest.replace(path / "latest_previous.pt")
        atomic_checkpoint(latest, progress)
        atomic_json(
            args.output / "progress.json",
            dict(
                phase="final_refit" if full else "search",
                trial=trial["id"],
                epoch=epoch,
                epochs=epochs,
                updated_at=timestamp(),
                pid=os.getpid(),
                best_epoch=progress["best_epoch"],
                validation=summary["validation"],
                checkpoint=str(latest),
                epoch_seconds=progress["epoch_seconds"],
            ),
        )
        print(
            f"{'Final' if full else 'Trial ' + str(trial['id'])} epoch {epoch}/{epochs}: "
            f"train={summary['train']} validation={summary['validation']}",
            flush=True,
        )

    torch.manual_seed(config["model_seed"])
    try:
        heads, best_report = stage._fit_shared_categories(
            features,
            validation,
            epochs=epochs,
            hyperparameters=trial["hyperparameters"],
            batch_size=config["batch_size"],
            sequence_decoder="ctc",
            training_statistics=True,
            train_on_all_data=full,
            resume_state=state,
            epoch_callback=after_epoch,
        )
    finally:
        stage._shared_validation_report = original_report
    assert heads["shared"]["epochs_trained"] == epochs
    del state
    gc.collect()
    torch.cuda.empty_cache()
    chosen = path / (f"epoch_{epochs:03d}.pt" if full else "best.pt")
    selected = torch.load(chosen, map_location="cpu", weights_only=True)
    model = stage._load_saved_shared_head(selected).cuda().eval()
    rows = detailed_predictions(model, features, path / "selected_diagnostics", validation)
    validation_rows = [r for r in rows if r["split"] == "validation"]
    nll = []
    for r in validation_rows:
        labels = (
            stage.MULTI_COMBINATION_LABELS
            if r["category"] == "multi"
            else (
                stage.SEQUENCE_PERMUTATION_LABELS if r["category"] == "sequence" else list("ABCD")
            )
        )
        nll.append(-np.log(max(r["probabilities"][list(labels).index(r["correct_answer"])], 1e-12)))
    history = [json.loads(x) for x in (path / "epoch_metrics.jsonl").read_text().splitlines()]
    best_epoch = selected["epochs_trained"]
    chosen_metrics = next(x for x in history if x["epoch"] == best_epoch)
    result = dict(
        trial=trial,
        epochs_completed=epochs,
        best_epoch=best_epoch,
        validation=aggregate(best_report),
        validation_nll=float(np.mean(nll)) if nll else None,
        train_at_best=chosen_metrics["train"],
        report=best_report,
        emotion_train_at_best=chosen_metrics["emotion"]["train"]["accuracy"],
        emotion_val_at_best=chosen_metrics["emotion"].get("validation", {}).get("accuracy"),
        checkpoint=str(chosen),
        checkpoint_sha256=sha256(chosen),
        provenance=provenance,
        label="final full-data epoch-200 checkpoint" if full else "validation-selected checkpoint",
    )
    if not full:
        last = torch.load(path / f"epoch_{epochs:03d}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(last["state_dict"])
        detailed_predictions(model, features, path / "final_epoch_diagnostics", validation)
    atomic_json(result_path, result)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run(args):
    import msvcrt

    if git("branch", "--show-current") != BRANCH or git("status", "--porcelain"):
        raise RuntimeError(
            "Training requires clean committed implementation on the requested branch"
        )
    config = json.loads((args.output / "experiment.json").read_text())
    pre = json.loads((args.output / "preflight.json").read_text())
    if pre["source_sha256"] != source_hashes():
        raise RuntimeError("Source differs from tested preflight")
    for split in ("train", "test"):
        if pre[f"{split}_cache_sha256"] != sha256(args.output / f"motionbert/{split}_features.npz"):
            raise ValueError("Feature overlay changed after preflight")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    with (args.output / "run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000003)
        try:
            features = load_features(args.data_project, args.output)
            install_for(features)
            features = attach_labels(features, args)
            split = pd.read_csv(args.output / "split_manifest.csv", dtype=str).set_index(
                "example_id"
            )
            validation = split.loc[features.qa_ids, "split"].to_numpy() == "val"
            results = []
            failed = []
            for trial in config["trials"]:
                try:
                    results.append(run_trial(args, config, features, validation, trial))
                except Exception:
                    error = traceback.format_exc()
                    print(error, flush=True)
                    folder = args.output / f"trial_{trial['id']:03d}"
                    folder.mkdir(exist_ok=True)
                    atomic_json(
                        folder / f"failure_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                        dict(configuration=trial, exception=error, at=timestamp()),
                    )
                    failed.append(trial["id"])
                    gc.collect()
                    torch.cuda.empty_cache()
            if failed:
                raise RuntimeError(
                    f"Failed trials are not completed configurations: {failed}; resume after repair"
                )
            assert len(results) == 50
            results.sort(
                key=lambda r: (-r["validation"]["exact"], r["validation_nll"], r["trial"]["id"])
            )
            table = []
            for result in results:
                table.append(
                    dict(
                        trial=result["trial"]["id"],
                        best_epoch=result["best_epoch"],
                        best_val_macro=result["validation"]["macro"],
                        best_val_exact=result["validation"]["exact"],
                        train_macro_at_best=result["train_at_best"]["macro"],
                        emotion_train_at_best=result["emotion_train_at_best"],
                        emotion_val_at_best=result["emotion_val_at_best"],
                        emotion_gap=result["emotion_train_at_best"] - result["emotion_val_at_best"],
                        **{k: v["validation_exact_accuracy"] for k, v in result["report"].items()},
                        **result["trial"]["hyperparameters"],
                    )
                )
            pd.DataFrame(table).to_csv(args.output / "search_summary.csv", index=False)
            atomic_json(args.output / "best_trial.json", results[0])
            print(pd.DataFrame(table).head(10).to_string(index=False), flush=True)
            best_folder = args.output / f"trial_{results[0]['trial']['id']:03d}"
            subject_probe(
                best_folder / "selected_diagnostics/emotion_train_embeddings.npz",
                args.output / "subject_probe.json",
            )
            final = run_trial(
                args,
                config,
                features,
                np.zeros(len(validation), bool),
                results[0]["trial"],
                full=True,
            )
            del features
            gc.collect()
            torch.cuda.empty_cache()
            test = load_features(args.data_project, args.output, "test")
            install_for(test)
            model = stage._load_saved_shared_head(
                torch.load(final["checkpoint"], map_location="cpu", weights_only=True)
            ).cuda()
            rows = detailed_predictions(
                model,
                test,
                args.output / "final_200/submission",
                np.zeros(len(test.qa_ids), bool),
                labeled=False,
            )
            predictions = {row["qa_id"]: row["predicted_answer"] for row in rows}
            assert len(predictions) == len(rows) == len(test.qa_ids)
            _, test_table, sample = load_tables(discover_dataset(args.data_root))
            submission = build_submission(test_table, sample, predictions)
            errors = validate_frame(submission, test_table, sample)
            if errors:
                raise ValueError(errors)
            destination = args.output / "final_200/submission/submission.csv"
            submission.to_csv(destination, index=False)
            atomic_json(
                args.output / "final_200/submission/provenance.json",
                dict(
                    checkpoint_sha256=final["checkpoint_sha256"],
                    config_sha256=sha256(args.output / "final_200/config.json"),
                    cache_sha256=pre["test_cache_sha256"],
                    submission_sha256=sha256(destination),
                    rows=len(submission),
                ),
            )
            from cuhkx.motionbert_report import write_report

            write_report(args.output)
            atomic_json(
                args.output / "progress.json",
                dict(
                    phase="complete",
                    updated_at=timestamp(),
                    submission=str(destination),
                    implementation_commit=git("rev-parse", "HEAD"),
                ),
            )
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "extract", "preflight", "run"])
    parser.add_argument("--data-project", type=Path, default=PROJECT.parents[1])
    parser.add_argument(
        "--data-root", type=Path, default=Path("D:/datasets/cuhk-x-large-model-track")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("D:/cuhkx-experiments/joint_set_motionbert_vrex")
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.8)
    globals()[args.command](args)


if __name__ == "__main__":
    main()
