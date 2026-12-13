import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data_toy"))

import make_toy_data  # noqa: E402


@pytest.fixture(scope="session")
def toy(tmp_path_factory):
    out = tmp_path_factory.mktemp("toy")
    heart = make_toy_data.make_heart(out)
    drug_train, drug_test = make_toy_data.make_druglib(out)
    eophtha = make_toy_data.make_eophtha(out)
    return {"heart": heart, "drug_train": drug_train, "drug_test": drug_test, "eophtha": eophtha}
