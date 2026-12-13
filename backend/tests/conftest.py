import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def synth_data(tmp_path_factory) -> Path:
    from make_synthetic_data import make
    return make(tmp_path_factory.mktemp("data") / "chest_xray", per_class=24, test_per_class=9, size=64)


@pytest.fixture(scope="session")
def trained_run(synth_data, tmp_path_factory) -> Path:
    """A tiny simple_cnn run (2 epochs, 64px) shared by pipeline and API tests."""
    from medivision.train import main
    out = tmp_path_factory.mktemp("runs")
    main(["--data-dir", str(synth_data), "--model", "simple_cnn", "--img-size", "64", "--epochs-scratch", "2",
          "--batch-size", "16", "--num-workers", "0", "--out-dir", str(out)])
    return out
