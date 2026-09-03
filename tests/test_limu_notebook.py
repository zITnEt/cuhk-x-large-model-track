import importlib.util
import json
import tarfile
from pathlib import Path

import pytest

from cuhkx.limu_search import sha256_file


@pytest.mark.parametrize("layout", ["archive", "direct", "nested"])
def test_notebook_bootstrap_verifies_all_kaggle_source_layouts(tmp_path, layout):
    script_path = Path(__file__).resolve().parents[1] / "scripts/prepare_limu_training.py"
    spec = importlib.util.spec_from_file_location("prepare_limu_training", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assets = tmp_path / "input/assets"
    assets.mkdir(parents=True)
    work = tmp_path / "working/project"
    work.parent.mkdir(parents=True)
    source = tmp_path / "original.py"
    source.write_text("example source preserved byte-for-byte\n")
    relative = "src/cuhkx/limu_search.py"
    archive_path = assets / "cuhkx_limu_source.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(source, arcname="project/" + relative)
    archive_hash = sha256_file(archive_path)
    if layout != "archive":
        destination = (
            assets / ("project" if layout == "direct" else "cuhkx_limu_source/project") / relative
        )
        destination.parent.mkdir(parents=True)
        destination.write_bytes(source.read_bytes())
        archive_path.unlink()
    manifest = assets / "limu9_experiment.json"
    manifest.write_text(
        json.dumps(
            {
                "experiment_id": "test",
                "folds": 5,
                "max_epochs": 200,
                "patience": 30,
                "window_temporal_encoders": 0,
                "visual_temporal_encoder": "none",
                "final_training_mode": "fresh",
            }
        )
    )
    publication = assets / "publication_manifest.json"
    publication.write_text(
        json.dumps(
            {
                "archive_sha256": archive_hash,
                "source_files": {relative: sha256_file(source)},
            }
        )
    )
    code = module.CODE.split("output = Path('/kaggle/working/limu9_kaggle')")[0]
    code = code.replace("Path('/kaggle/input')", f"Path({str(tmp_path / 'input')!r})")
    code = code.replace("Path('/kaggle/working/project')", f"Path({str(work)!r})")
    exec(
        compile(code, "bootstrap", "exec"),
        {
            "EXPERIMENT_SHA256": sha256_file(manifest),
            "PUBLICATION_SHA256": sha256_file(publication),
        },
    )
    assert (work / relative).read_bytes() == source.read_bytes()
