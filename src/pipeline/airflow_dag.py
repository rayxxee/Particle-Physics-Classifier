"""
Apache Airflow DAG definition for scheduled particle physics ML retraining & promotion.

Imports Airflow cleanly when installed and falls back gracefully so syntax, tests,
and static checks succeed in lightweight environments without Airflow.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

DAG_ID = "particle_physics_classifier_pipeline"
MODEL_TASKS = ["mlp", "xgboost", "lightgbm", "gnn", "transformer", "normalizing_flow"]

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator

    AIRFLOW_AVAILABLE = True
except ImportError:
    AIRFLOW_AVAILABLE = False
    DAG = None  # type: ignore[assignment,misc]
    PythonOperator = None  # type: ignore[assignment,misc]


def _task_download_data(**_: Any) -> None:
    from data.scripts.download_higgs import main as download_main

    download_main()


def _task_validate_data(**_: Any) -> None:
    from data.scripts.validate_data import validate_file

    report = validate_file("data/raw/HIGGS.csv", max_rows=100_000)
    if not report.get("passed"):
        raise ValueError(f"Data validation failed: {report}")


def _task_compute_features(**_: Any) -> None:
    from src.pipeline.training_pipeline import TrainingPipeline

    TrainingPipeline()._prepare_data()


def _task_train_model(model_type: str, **_: Any) -> dict[str, Any]:
    from src.pipeline.training_pipeline import TrainingPipeline

    return TrainingPipeline().run(model_type=model_type, promote_to_production=True)


def _task_evaluate_and_compare(**_: Any) -> list[dict[str, Any]]:
    from src.experiment_tracking.experiment_registry import ExperimentRegistry

    return ExperimentRegistry().get_leaderboard()


def build_dag() -> Any:
    """Construct and return the Airflow DAG (or a descriptive dict if Airflow absent)."""
    if not AIRFLOW_AVAILABLE:
        return {
            "dag_id": DAG_ID,
            "schedule": "@weekly",
            "tasks": ["download_data", "validate_data", "compute_features"]
            + [f"train_{m}" for m in MODEL_TASKS]
            + ["compare_models"],
        }

    default_args = {
        "owner": "hep-ml-team",
        "depends_on_past": False,
        "retries": 1,
        "retry_delay": timedelta(minutes=5),
    }

    with DAG(
        dag_id=DAG_ID,
        default_args=default_args,
        description="End-to-end CERN/HIGGS particle physics ML pipeline",
        schedule="@weekly",
        start_date=datetime(2026, 1, 1),
        catchup=False,
        tags=["hep", "mlops", "particle-physics"],
    ) as dag_obj:
        download = PythonOperator(task_id="download_data", python_callable=_task_download_data)
        validate = PythonOperator(task_id="validate_data", python_callable=_task_validate_data)
        features = PythonOperator(
            task_id="compute_features", python_callable=_task_compute_features
        )
        compare = PythonOperator(
            task_id="compare_models", python_callable=_task_evaluate_and_compare
        )

        train_ops = [
            PythonOperator(
                task_id=f"train_{arch}",
                python_callable=_task_train_model,
                op_kwargs={"model_type": arch},
            )
            for arch in MODEL_TASKS
        ]

        download >> validate >> features >> train_ops >> compare
    return dag_obj


dag = build_dag()
