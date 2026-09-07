"""Independent local recovery and remote session supervision for one campaign."""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import shutil
import subprocess
import time
import uuid
import zipfile
from pathlib import Path

import psutil

FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
TRANSIENT = ("out of memory", "cublas_status_execution_failed", "cublas_status_alloc_failed")


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {} if default is None else default


def checkpoint_signature(root, final=False):
    parent = root / ("final_all_data" if final else "laptop")
    checkpoints = sorted(parent.rglob("resume.pt"))
    return tuple(
        (str(p.relative_to(root)), p.stat().st_mtime_ns, p.stat().st_size) for p in checkpoints
    )


def find_existing_worker(root, workspace):
    """Do not spawn over an orphaned worker after a supervisor restart."""
    expected = str((workspace / "scripts/run_holdout_memory_safe.py").resolve()).casefold()
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            command = process.info["cmdline"] or []
            if expected not in [str(x).casefold() for x in command] or "--output" not in command:
                continue
            output = Path(command[command.index("--output") + 1]).resolve()
            if output == root.resolve():
                return process.info["pid"]
        except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError, IndexError):
            continue
    return None


class LocalWorker:
    def __init__(
        self, root, workspace, *, final=False, factory=subprocess.Popen, clock=time.monotonic
    ):
        self.root, self.workspace = root, workspace
        self.final, self.factory, self.clock = final, factory, clock
        self.process = None
        self.state = "pending"
        self.attempt = 0
        self.failures = 0
        self.signature = None
        self.retry_at = 0
        self.error = None
        self.log_path = None
        self.started = None

    def start(self):
        self.attempt += 1
        folder = self.root / "attempt_logs"
        folder.mkdir(exist_ok=True)
        stamp = f"{time.time_ns()}-{uuid.uuid4().hex[:12]}"
        self.log_path = folder / f"{'final' if self.final else 'laptop'}-{stamp}.log"
        env = dict(os.environ, PYTHONPATH=str(self.root / "runtime"))
        env["PYTORCH_CUDA_ALLOC_CONF"] = "garbage_collection_threshold:0.8,max_split_size_mb:128"
        args = [
            str(self.workspace / ".venv/Scripts/python.exe"),
            "-u",
            str(self.workspace / "scripts/run_holdout_memory_safe.py"),
            "refit" if self.final else "run",
            "--features",
            str(self.workspace / "artifacts/features/stage2_train_hierarchical_aux12_v2.npz"),
            "--manifest",
            str(self.root / "manifest.json"),
            "--output",
            str(self.root),
        ]
        if not self.final:
            args += ["--worker", "laptop"]
        with self.log_path.open("w", encoding="utf-8") as log:
            self.process = self.factory(
                args,
                cwd=self.workspace,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=FLAGS,
            )
        self.state = "running"
        self.started = time.time()

    def tick(self):
        if self.state in ("complete", "needs_attention"):
            return
        if self.process is None:
            if self.clock() >= self.retry_at:
                self.start()
            return
        code = self.process.poll()
        if code is None:
            return
        if code == 0:
            self.state = "complete"
            return
        log = self.log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
        signature = checkpoint_signature(self.root, self.final)
        if signature != self.signature:
            self.failures = 0
            self.signature = signature
        self.failures += 1
        self.error = {"returncode": code, "log": str(self.log_path), "tail": log[-2000:]}
        self.process = None
        transient = any(marker in log.lower() for marker in TRANSIENT)
        if transient and self.failures <= 2 and self.attempt < 20:
            self.state = "retry_wait"
            self.retry_at = self.clock() + 30 * self.failures
        else:
            self.state = "needs_attention"

    def snapshot(self):
        parent = self.root / ("final_all_data" if self.final else "laptop")
        progress = read_json(parent / "progress.json")
        return {
            "state": self.state,
            "pid": self.process.pid if self.process else None,
            "attempt": self.attempt,
            "log": str(self.log_path),
            "error": self.error,
            "trial": progress.get("trial"),
            "epoch": progress.get("epochs_trained"),
            "completed_configurations": len(list(parent.glob("trial_*/result.json"))),
            "last_progress_age_seconds": (
                time.time() - (parent / "progress.json").stat().st_mtime
                if (parent / "progress.json").exists()
                else None
            ),
        }


class RemoteWorker:
    def __init__(self, root, workspace):
        self.root, self.workspace = root, workspace
        self.state = "checking"
        self.error = None
        self.failures = 0
        self.session_path = root / "remote_session.json"

    def cli(self, *args, cwd=None):
        result = subprocess.run(
            [str(self.workspace / ".venv/Scripts/kaggle.exe"), *map(str, args)],
            cwd=cwd or self.workspace,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            creationflags=FLAGS,
            timeout=3600,
        )
        if result.returncode:
            raise RuntimeError((result.stderr or result.stdout)[-4000:])
        return result.stdout

    def step(self):
        from run_holdout_campaign import KERNEL, notebook, write_json

        session = read_json(self.session_path, {"session": 1, "phase": "pushed"})
        if session.get("phase") == "uploaded":
            if time.time() - session["uploaded_at"] < 120:
                return {"state": "dataset_processing", "session": session["session"]}
            notebook(self.root, session["session"])
            self.cli("kernels", "push", "-p", self.root / "kaggle_notebook")
            write_json(self.session_path, {"session": session["session"], "phase": "pushed"})
            return {"state": "submitted", "session": session["session"]}
        remote_status = self.cli("kernels", "status", KERNEL)
        if not any(s in remote_status.upper() for s in ("COMPLETE", "ERROR", "CANCELLED")):
            return {
                "state": "running_or_queued",
                "detail": remote_status.strip(),
                "session": session["session"],
            }
        download = self.root / f"remote_sessions/session_{session['session']:03d}"
        self.cli("kernels", "output", KERNEL, "-p", download, "--force", "--quiet")
        receipt = read_json(download / "holdout_results/session_started.json")
        if receipt.get("session") != session["session"]:
            raise RuntimeError(
                "Current-session output unavailable; preserving remote job for inspection"
            )
        remote = download / "holdout_results/kaggle"
        progress = read_json(remote / "progress.json")
        if not remote.exists():
            raise RuntimeError("Kaggle failed before producing checkpoints; inspect downloaded log")
        shutil.copytree(remote, self.root / "kaggle", dirs_exist_ok=True)
        if progress.get("status") == "complete":
            return {"state": "complete", "session": session["session"]}
        if progress.get("status") != "paused":
            raise RuntimeError("Unexpected Kaggle failure; downloaded checkpoints retained")
        bundle = self.root / "kaggle_dataset"
        with zipfile.ZipFile(bundle / "resume.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(remote.rglob("*")):
                if path.is_file():
                    archive.write(path, "kaggle/" + path.relative_to(remote).as_posix())
        self.cli(
            "datasets",
            "version",
            "-p",
            ".",
            "-m",
            f"Resume holdout session {session['session'] + 1}",
            "-q",
            cwd=bundle,
        )
        write_json(
            self.session_path,
            {"session": session["session"] + 1, "phase": "uploaded", "uploaded_at": time.time()},
        )
        return {"state": "dataset_processing", "session": session["session"] + 1}


@contextlib.contextmanager
def exclusive_campaign(root):
    import msvcrt

    handle = (root / "supervisor.lock").open("a+b")
    handle.write(b"0")
    handle.flush()
    handle.seek(0)
    try:
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        handle.close()
        raise RuntimeError("A supervisor already owns this campaign") from None
    try:
        yield
    finally:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.close()


def run_campaign(root, workspace, laptop_pid=None):
    from run_holdout_campaign import ExistingLaptop, write_json

    with exclusive_campaign(root), concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        import ctypes

        # Keep the system awake only while this supervisor owns the training campaign.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            local = LocalWorker(root, workspace)
            laptop_pid = laptop_pid or find_existing_worker(root, workspace)
            if laptop_pid:
                local.process = ExistingLaptop(laptop_pid)
                local.state = "running"
                prior = read_json(root / "campaign_status.json").get("laptop", {})
                local.log_path = Path(prior.get("log") or root / "laptop.log")
            remote = RemoteWorker(root, workspace)
            future = None
            next_remote = 0
            remote_snapshot = {"state": "checking"}
            final = None
            while True:
                local.tick()
                now = time.monotonic()
                if future is not None and future.done():
                    try:
                        remote_snapshot = future.result()
                        remote.failures = 0
                    except Exception as error:
                        remote.failures += 1
                        remote_snapshot = {
                            "state": "retrying",
                            "error": str(error),
                            "failures": remote.failures,
                        }
                    future = None
                    next_remote = now + min(900, 300 * max(1, remote.failures))
                if future is None and now >= next_remote and remote_snapshot["state"] != "complete":
                    future = pool.submit(remote.step)
                if local.state == "complete" and remote_snapshot["state"] == "complete":
                    if final is None:
                        final = LocalWorker(root, workspace, final=True)
                    final.tick()
                state = "searching"
                if local.state == "needs_attention" or (final and final.state == "needs_attention"):
                    state = "needs_attention"
                elif final:
                    state = (
                        "complete"
                        if final.state == "complete"
                        else "refitting_one_model_on_all_data"
                    )
                memory = psutil.virtual_memory()
                record = {
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "supervisor_pid": os.getpid(),
                    "status": state,
                    "laptop": local.snapshot(),
                    "kaggle": remote_snapshot,
                    "system_ram_available_gib": memory.available / 1024**3,
                    "disk_free_gib": shutil.disk_usage(root).free / 1024**3,
                }
                if final:
                    record["final"] = final.snapshot()
                write_json(root / "campaign_status.json", record)
                with (root / "supervision_history.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(record) + "\n")
                if state == "complete":
                    return
                # Local failures remain visible; remote monitoring continues independently.
                time.sleep(20)
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
