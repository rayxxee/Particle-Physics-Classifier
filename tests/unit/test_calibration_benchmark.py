import json

import numpy as np

from src.evaluation.benchmark import (
    ModelBenchmark,
    background_rejection_at_fpr,
    punzi_figure_of_merit,
    signal_significance,
)
from src.evaluation.calibration import ProbabilityCalibrator, compute_ece, evaluate_calibration
from src.evaluation.roc_analysis import bootstrap_roc_ci


class _DummyPredictor:
    def __init__(self, shift: float = 0.0):
        self.shift = shift

    def predict_proba(self, X):
        X_arr = np.asarray(X, dtype=np.float32)
        logits = X_arr[:, 0] * 1.5 + self.shift
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)

    def summary(self):
        return {"n_parameters": 100, "fit_time_s": 0.5}


def test_calibration_isotonic_and_platt(tmp_path):
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=500)
    raw = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.15, size=500), 0.01, 0.99)

    for method in ("isotonic", "platt"):
        cal = ProbabilityCalibrator(method=method).fit(raw, y)
        probs = cal.transform(raw)
        assert probs.shape == raw.shape
        assert np.all((probs >= 0.0) & (probs <= 1.0))

        save_file = tmp_path / f"cal_{method}.joblib"
        cal.save(save_file)
        loaded = ProbabilityCalibrator.load(save_file)
        np.testing.assert_allclose(probs, loaded.transform(raw), rtol=1e-5)

        metrics = evaluate_calibration(y, raw, probs, plot_path=tmp_path / f"rel_{method}.png")
        assert metrics["calibrated_ece"] <= metrics["raw_ece"] + 0.02
        assert (tmp_path / f"rel_{method}.png").exists()


def test_bootstrap_roc_ci():
    rng = np.random.default_rng(10)
    y = np.array([0] * 100 + [1] * 100)
    scores = np.clip(0.25 + 0.5 * y + rng.normal(0, 0.15, size=200), 0.0, 1.0)
    res = bootstrap_roc_ci(y, scores, n_bootstrap=50, n_grid=40)
    assert len(res["fpr"]) == 40
    assert len(res["tpr_mean"]) == 40
    assert res["auc"] > 0.8
    assert res["auc_ci68"][0] <= res["auc_ci68"][1]


def test_model_benchmark_compare(tmp_path):
    rng = np.random.default_rng(7)
    X_test = rng.normal(size=(200, 10)).astype(np.float32)
    y_test = (X_test[:, 0] > 0).astype(int)

    models = {"m1": _DummyPredictor(0.0), "m2": _DummyPredictor(0.2)}
    bench = ModelBenchmark(output_dir=tmp_path)
    out = bench.compare(models, X_test, y_test, n_bootstrap=20)

    assert len(out["leaderboard"]) == 2
    assert out["leaderboard"][0]["rank"] == 1
    assert (tmp_path / "benchmark_leaderboard.json").exists()
    assert (tmp_path / "multi_model_roc.png").exists()
    loaded = json.loads((tmp_path / "benchmark_leaderboard.json").read_text())
    assert loaded["n_test_events"] == 200
    assert compute_ece(y_test, models["m1"].predict_proba(X_test)) >= 0.0
    assert signal_significance(25.0, 25.0) == 5.0
    assert punzi_figure_of_merit(0.5, 25.0) > 0
    assert (
        background_rejection_at_fpr(y_test, models["m1"].predict_proba(X_test))[
            "background_rejection"
        ]
        >= 1.0
    )
