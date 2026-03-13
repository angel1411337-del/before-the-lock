import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "figure10_lid_profiles.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("figure10_lid_profiles", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_build_figure10_writes_png_and_pdf(tmp_path):
    module = _load_module()
    output_paths = module.build_figure(output_dir=tmp_path, data_dir=REPO_ROOT / "data" / "small_models")
    assert {path.suffix for path in output_paths} == {".png", ".pdf"}
    for path in output_paths:
        assert path.exists()
        assert path.stat().st_size > 0
