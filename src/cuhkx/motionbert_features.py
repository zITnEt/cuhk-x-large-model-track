"""Atomic recording caches. Raw Z never enters pretrained XY/confidence input."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch

from .motionbert import CONFIG, ENCODER, H36M_MAPPING, JOINT_NAMES, REVISION, sha256
from .stgcnpp_features import STAMP

CHUNK = 243
STRIDE = 162


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def read_recording(unit):
    files = sorted((Path(unit) / "Skeleton/predictions").glob("*.json"))
    stamped, identity = [], hashlib.sha256()
    unaligned = 0
    for file in files:
        match = STAMP.search(file.name)
        raw = file.read_bytes()
        identity.update(file.name.encode() + raw)
        if not match:
            unaligned += 1
            continue
        stamped.append((datetime.strptime(match[1], "%Y-%m-%d_%H-%M-%S.%f"), raw))
    stamped.sort(key=lambda x: x[0])
    stats = dict(
        files=len(files),
        invalid_frames=0,
        multiple_people_frames=0,
        source_sha256=identity.hexdigest(),
        unaligned_files=unaligned,
    )
    # Frame-number-only exports do not establish a recording clock or frame rate.
    # Do not compact gaps or fabricate timing; mask this recording explicitly.
    if unaligned:
        stats["timing_status"] = "missing_filename_timestamps_recording_masked"
        return np.empty(0), np.empty((0, 17, 3)), np.empty((0, 17), bool), 0.0, stats
    if not stamped:
        return np.empty(0), np.empty((0, 17, 3)), np.empty((0, 17), bool), 0.0, stats
    clock = np.array([(x[0] - stamped[0][0]).total_seconds() for x in stamped])
    if np.any(np.diff(clock) <= 0):
        raise ValueError("Timestamps must be unique and increasing")
    step = float(np.median(np.diff(clock))) if len(clock) > 1 else 0.1
    times, poses, validity = [], [], []
    previous, last = None, -np.inf
    for second, (_, raw) in zip(clock, stamped, strict=True):
        candidates = []
        try:
            payload = json.loads(raw)
        except (ValueError, UnicodeError):
            payload = []
        for person in payload if isinstance(payload, list) else []:
            try:
                pose = np.asarray(person["keypoints"], dtype=np.float32)
                scores = np.asarray(person.get("keypoint_scores", np.ones(17)), dtype=float)
            except (ValueError, KeyError, TypeError):
                continue
            if pose.shape != (17, 3) or scores.shape != (17,):
                continue
            valid = np.isfinite(pose).all(-1) & np.isfinite(scores) & (scores > 0)
            if not valid[[0, 7, 11, 14]].all() or valid.sum() < 4:
                continue
            width = np.linalg.norm(pose[14] - pose[11])
            if width < 1e-6:
                continue
            clean = np.where(valid[:, None], pose, 0).astype(np.float32)
            shape = (clean - clean[:1]) / width
            candidates.append((clean, valid, shape))
        if not candidates:
            stats["invalid_frames"] += 1
            continue
        stats["multiple_people_frames"] += int(len(candidates) > 1)
        if second - last > 0.5:
            previous = None

        def distance(item):
            shared = item[1] & previous[1]
            return np.mean((item[2][shared] - previous[2][shared]) ** 2)

        chosen = min(candidates, key=distance) if previous is not None else candidates[0]
        poses.append(chosen[0])
        validity.append(chosen[1])
        times.append(second + step / 2)
        previous, last = chosen, second
    return (
        np.asarray(times),
        np.asarray(poses, dtype=np.float32).reshape(-1, 17, 3),
        np.asarray(validity, bool).reshape(-1, 17),
        float(clock[-1] + step),
        stats,
    )


def xyconf(poses, valid):
    """One segment-wide XY bounding square (1st/99th percentiles), centered.

    No per-frame centering, rotation, inferred intrinsics or Z-derived scale.
    Robust extrema determine the scale; outliers are not clipped, preserving
    motion. Missing observations are zero XY/confidence, never valid zero poses.
    """
    poses = np.asarray(poses, np.float32)[:, H36M_MAPPING]
    valid = np.asarray(valid, bool)[:, H36M_MAPPING]
    result = np.zeros_like(poses)
    if not valid.any():
        return result
    low, high = np.quantile(poses[..., :2][valid], [0.01, 0.99], axis=0)
    scale = max(float(np.max(high - low)), 1e-6)
    result[..., :2] = (poses[..., :2] - (low + high) / 2) * (2 / scale)
    result[~valid] = 0
    result[..., 2] = valid.astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite XY/confidence")
    return result


def chunk_slices(length):
    if length < 1:
        return []
    starts = list(range(0, max(1, length - CHUNK + 1), STRIDE))
    tail = max(0, length - CHUNK)
    if starts[-1] != tail:
        starts.append(tail)
    return [slice(start, min(length, start + CHUNK)) for start in starts]


def frame_representations(model, inputs, device):
    """Batch size one bounds memory; overlaps averaged exactly once per frame."""
    total = np.zeros((len(inputs), 17, 512), np.float32)
    counts = np.zeros(len(inputs), np.int32)
    with torch.inference_mode():
        for part in chunk_slices(len(inputs)):
            x = torch.from_numpy(inputs[part][None]).to(device)
            rep = model.get_representation(x)[0].cpu().numpy()
            if rep.shape != (len(inputs[part]), 17, 512) or not np.isfinite(rep).all():
                raise ValueError("Invalid MotionBERT representation")
            total[part] += rep
            counts[part] += 1
    if len(inputs) and (counts == 0).any():
        raise AssertionError("Chunk coverage lost frames")
    return total / counts[:, None, None].clip(min=1), len(chunk_slices(len(inputs)))


def pool_bins(times, poses, valid, representations, duration, windows=64):
    motion = np.zeros((windows, 512), np.float32)
    depth = np.zeros((windows, 68), np.float32)
    mask = np.zeros(windows, bool)
    if not len(times):
        return motion, depth, mask
    bins = np.minimum((times / duration * windows).astype(int), windows - 1)
    z = poses[..., 2] - poses[:, :1, 2]
    zvalid = valid & valid[:, :1]
    delta = np.zeros_like(z)
    dvalid = np.zeros_like(zvalid)
    delta[1:] = np.diff(z, axis=0)
    dvalid[1:] = zvalid[1:] & zvalid[:-1] & (np.diff(times)[:, None] <= 0.5)
    for index in range(windows):
        chosen = bins == index
        if not chosen.any():
            continue
        frame = (representations[chosen] * valid[chosen, :, None]).sum(1)
        frame /= valid[chosen].sum(1).clip(min=1)[:, None]
        motion[index] = frame.mean(0)
        mask[index] = valid[chosen].any()
        for joint in range(17):
            values = z[chosen & zvalid[:, joint], joint]
            changes = delta[chosen & dvalid[:, joint], joint]
            depth[index, joint * 4 : joint * 4 + 4] = (
                float(values.mean()) if len(values) else 0.0,
                float(values.std(ddof=0)) if len(values) else 0.0,
                float(changes.mean()) if len(changes) else 0.0,
                float(changes.std(ddof=0)) if len(changes) else 0.0,
            )
    if not np.isfinite(motion).all() or not np.isfinite(depth).all():
        raise ValueError("Nonfinite cached features")
    return motion, depth, mask


def contract(checkpoint):
    return dict(
        encoder=ENCODER,
        upstream_revision=REVISION,
        checkpoint=str(checkpoint),
        checkpoint_sha256=sha256(checkpoint),
        model_config=CONFIG,
        joint_names=JOINT_NAMES,
        h36m_mapping=H36M_MAPPING,
        normalization="segment-wide XY q01/q99 centered isotropic square, no clipping",
        confidence="1 finite observed joint with positive score; 0 invalid; never Z",
        depth="per-joint root-relative Z mean/population std/delta mean/population std; raw units",
        temporal_windows=64,
        chunk_length=CHUNK,
        stride=STRIDE,
        overlap=CHUNK - STRIDE,
        gap_seconds=0.5,
        alignment="filename relative time + half median step",
        missing_policy="zero features and explicit false bin mask; no interpolation",
        output_dimensions=[512, 68],
        frozen=True,
        extractor_sha256=sha256(__file__),
        backbone_sha256=sha256(Path(__file__).parent / "vendor/motionbert/dstformer.py"),
    )


def encode_recording(model, unit, cache, model_contract, device="cuda"):
    times, poses, valid, duration, stats = read_recording(unit)
    key = hashlib.sha256(json.dumps(model_contract, sort_keys=True).encode()).hexdigest()
    if Path(cache).exists():
        try:
            with np.load(cache, allow_pickle=False) as old:
                meta = json.loads(str(old["metadata"].item()))
                if (
                    meta["contract_sha256"] == key
                    and meta["source_sha256"] == stats["source_sha256"]
                ):
                    arrays = [old[k] for k in ("motion", "depth", "valid")]
                    if [a.shape for a in arrays] == [(64, 512), (64, 68), (64,)]:
                        if all(np.isfinite(a).all() for a in arrays):
                            return (*arrays, meta)
        except (OSError, ValueError, KeyError, EOFError):
            pass
    reps = np.zeros((len(times), 17, 512), np.float32)
    chunks = 0
    cuts = np.r_[0, np.flatnonzero(np.diff(times) > 0.5) + 1, len(times)]
    for start, stop in zip(cuts[:-1], cuts[1:], strict=True):
        if stop <= start:
            continue
        inputs = xyconf(poses[start:stop], valid[start:stop])
        reps[start:stop], count = frame_representations(model, inputs, device)
        chunks += count
    motion, depth, mask = pool_bins(times, poses, valid, reps, duration)
    meta = dict(
        stats,
        contract_sha256=key,
        chunks=chunks,
        frames=len(times),
        duration=duration,
        valid_bins=int(mask.sum()),
        valid_joints=int(valid.sum()),
        joint_observations=int(valid.size),
        created_at=datetime.now(UTC).isoformat(),
    )
    atomic_npz(
        cache,
        motion=motion,
        depth=depth,
        valid=mask,
        metadata=np.asarray(json.dumps(meta, sort_keys=True)),
    )
    return motion, depth, mask, meta
