"""Run the frozen worker with bounded feature residency on GPU and in RAM."""

import json
import runpy
import sys
from pathlib import Path

import torch
from holdout_streaming import install_streaming

if __name__ == "__main__":
    root = Path(sys.argv[sys.argv.index("--output") + 1])
    manifest = json.loads(Path(sys.argv[sys.argv.index("--manifest") + 1]).read_text())
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.65)
    install_streaming(root, manifest)
    print(
        "Memory mode: disk-backed batch streaming; batch size and precision unchanged.", flush=True
    )
    runpy.run_module("cuhkx.holdout_search", run_name="__main__")
