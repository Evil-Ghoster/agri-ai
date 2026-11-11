from pathlib import Path

import joblib
import pytest

from src.train import DATA_PATH, train


@pytest.mark.skipif(not DATA_PATH.exists(), reason="Dataset non fourni")
def test_training_exports_model(tmp_path: Path) -> None:
    metrics = train(DATA_PATH)
    model = joblib.load(Path("models/model.pkl"))
    assert metrics["best_model"]
    assert hasattr(model, "predict_proba")
