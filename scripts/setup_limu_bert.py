"""Install pinned original LIMU-BERT inference code and four encoder checkpoints.

No training datasets, classifier checkpoints, or legacy dependency pins are
installed. Only two absolute imports are changed to package-relative imports;
all model computations and checkpoint bytes are unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

REVISION = "decffee7ecb4e2e5d7244b1a759cb80b752dc6c2"
REPOSITORY = "https://github.com/dapowan/LIMU-BERT-Public"
FILES = {
    "LICENSE.md": "3947c3465fe53f2ae9e765449bf7cd1241b0cf13",
    "README.md": "75b361199f385b70ca85c7a5427231b5aea8ae24",
    "config.py": "1615c2bde9dad6c2714282ff972890185c458884",
    "config/limu_bert.json": "1cc034f6bb605422679b048b4ee4cced8125105b",
    "models.py": "02b4da7dc08a246ec91eedb148b7bcbfe72391f0",
    "utils.py": "ec2404cf20973b9f0dc2ae05594ccc85c82ad451",
    "saved/pretrain_base_hhar_20_120/hhar.pt": "3035c4cbfb669cb17af2b4d03e71770acecb298c",
    "saved/pretrain_base_motion_20_120/motion.pt": "485dc3346560b7644263efeabdd5740de137b481",
    "saved/pretrain_base_shoaib_20_120/shoaib.pt": "ca16747e447ca710fcef619b239be53cc438daaf",
    "saved/pretrain_base_uci_20_120/uci.pt": "d8dd11598344c78e32a07dfaf79aa87bc0cc53ae",
}
IMPORT_PATCHES = {
    "models.py": (b"from utils import ", b"from .utils import "),
    "utils.py": (b"from config import ", b"from .config import "),
}
PACKAGE_INIT = (
    '"""Original LIMU-BERT; see LICENSE.md and installation.json."""\n'
    "from .config import PretrainModelConfig\n"
    "from .models import LIMUBertModel4Pretrain\n"
)


def install(root: Path) -> dict:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    hashes = {}
    downloaded = 0
    for relative, expected_blob in FILES.items():
        path = root / relative
        data = path.read_bytes() if path.is_file() else b""
        patch = IMPORT_PATCHES.get(relative)
        # Reverse our import-only patch when checking a previous installation.
        original = data.replace(patch[1], patch[0]) if patch else data
        blob = hashlib.sha1(f"blob {len(original)}\0".encode() + original).hexdigest()
        if blob != expected_blob:
            url = f"https://raw.githubusercontent.com/dapowan/LIMU-BERT-Public/{REVISION}/{relative}"
            request = urllib.request.Request(url, headers={"User-Agent": "CUHKX-LIMU-Setup"})
            with urllib.request.urlopen(request, timeout=30) as response:
                original = response.read(2_000_000)
            blob = hashlib.sha1(f"blob {len(original)}\0".encode() + original).hexdigest()
            if blob != expected_blob:
                raise ValueError(f"Upstream hash mismatch for {relative}; refusing installation")
            downloaded += 1
        data = original
        if patch:
            if data.count(patch[0]) != 1:
                raise ValueError(f"Unexpected import structure in {relative}")
            data = data.replace(*patch)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
        hashes[relative] = hashlib.sha256(data).hexdigest()
    (root / "__init__.py").write_bytes(PACKAGE_INIT.encode())
    hashes["__init__.py"] = hashlib.sha256(PACKAGE_INIT.encode()).hexdigest()
    manifest = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "license": "MIT; see LICENSE.md",
        "upstream_git_blob_sha1": FILES,
        "modifications": ["models.py: relative utils import", "utils.py: relative config import"],
        "sha256": hashes,
    }
    (root / "installation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"root": str(root), "revision": REVISION, "downloaded_files": downloaded}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path,
        default=Path(__file__).resolve().parents[1] / "third_party/limu_bert_original",
    )
    print(json.dumps(install(parser.parse_args().root), indent=2))


if __name__ == "__main__":
    main()
