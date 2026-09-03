"""Download and checksum-verify the official NTU120 XSub joint checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

from cuhkx.stgcnpp import CHECKPOINT_SHA256, CHECKPOINT_URL, DEFAULT_CHECKPOINT


def install(output: Path) -> Path:
    if output.exists():
        if hashlib.sha256(output.read_bytes()).hexdigest() == CHECKPOINT_SHA256:
            return output
        raise ValueError(f"Existing checkpoint has the wrong checksum: {output}")
    with urllib.request.urlopen(CHECKPOINT_URL, timeout=60) as response:
        data = response.read(50_000_001)
    if hashlib.sha256(data).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Downloaded checkpoint checksum mismatch; nothing installed")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".download")
    temporary.write_bytes(data)
    temporary.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    print(install(parser.parse_args().output))
