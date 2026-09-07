import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/holdout_supervision.py"
spec = importlib.util.spec_from_file_location("holdout_supervision", SCRIPT)
supervision = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = supervision
spec.loader.exec_module(supervision)


class Process:
    pid = 123
    code = None

    def poll(self):
        return self.code


def worker(tmp_path):
    process = Process()
    moment = [100.0]
    local = supervision.LocalWorker(
        tmp_path, tmp_path, factory=lambda *a, **k: process, clock=lambda: moment[0]
    )
    return local, process, moment


def test_transient_failure_waits_then_resumes_without_stale_log(tmp_path):
    local, process, moment = worker(tmp_path)
    local.tick()
    first = local.log_path
    first.write_text("CUDA error: out of memory")
    process.code = 1
    local.tick()
    assert local.state == "retry_wait"
    local.tick()
    assert local.attempt == 1
    moment[0] += 31
    process.code = None
    local.tick()
    assert local.attempt == 2 and local.log_path != first
    local.log_path.write_text("ValueError: data contract mismatch")
    process.code = 1
    local.tick()
    assert local.state == "needs_attention"  # old OOM must not mask a new real bug


def test_repeated_failure_is_bounded_and_success_does_not_restart(tmp_path):
    local, process, moment = worker(tmp_path)
    for _ in range(3):
        process.code = None
        local.tick()
        local.log_path.write_text("CUBLAS_STATUS_EXECUTION_FAILED")
        process.code = 1
        local.tick()
        moment[0] += 100
    assert local.state == "needs_attention"
    local.tick()
    assert local.attempt == 3
    other = tmp_path / "other"
    other.mkdir()
    local, process, _ = worker(other)
    local.tick()
    process.code = 0
    local.tick()
    local.tick()
    assert local.state == "complete" and local.attempt == 1


@pytest.mark.skipif(sys.platform != "win32", reason="Windows supervisor lock")
def test_second_supervisor_is_rejected_and_lock_released(tmp_path):
    with supervision.exclusive_campaign(tmp_path):
        with pytest.raises(RuntimeError, match="already owns"):
            with supervision.exclusive_campaign(tmp_path):
                pass
    with supervision.exclusive_campaign(tmp_path):
        pass
