"""Unit tests for drift-triggered retraining and Airflow DAG definition."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.pipeline.airflow_dag import DAG_ID, MODEL_TASKS, build_dag
from src.pipeline.retraining_trigger import RetrainingTrigger


def test_retraining_trigger_dry_run():
    rng = np.random.default_rng(12)
    ref = pd.DataFrame({f"f{i}": rng.normal(0, 1, size=200) for i in range(4)})
    same = pd.DataFrame({f"f{i}": rng.normal(0, 1, size=200) for i in range(4)})
    shifted = pd.DataFrame({f"f{i}": rng.normal(4.0, 1, size=200) for i in range(4)})

    trigger = RetrainingTrigger(drift_threshold=0.25)
    no_retrain = trigger.evaluate_and_trigger(ref, same, dry_run=True)
    assert no_retrain["retrain_triggered"] is False

    yes_retrain = trigger.evaluate_and_trigger(ref, shifted, dry_run=True)
    assert yes_retrain["retrain_triggered"] is True
    assert yes_retrain["dry_run"] is True


def test_airflow_dag_definition():
    dag_obj = build_dag()
    assert DAG_ID == "particle_physics_classifier_pipeline"
    assert len(MODEL_TASKS) == 6
    assert dag_obj is not None
