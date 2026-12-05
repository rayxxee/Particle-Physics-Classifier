"""
Evaluation pipeline for particle physics classifier models.

Computes standard HEP and ML evaluation metrics:
  - ROC AUC + bootstrap confidence intervals
  - Precision-Recall AUC (Average Precision)
  - Threshold sweep (accuracy, F1, precision, recall)
  - Probability calibration (Platt, isotonic, ECE, Brier)
  - Punzi Figure of Merit (FOM) and S/sqrt(B)
  - Multi-model head-to-head benchmarking
"""

from src.evaluation.benchmark import (
    ModelBenchmark,
    background_rejection_at_fpr,
    punzi_figure_of_merit,
    signal_significance,
)
from src.evaluation.calibration import ProbabilityCalibrator, compute_ece, evaluate_calibration
from src.evaluation.evaluation_pipeline import (
    EvaluationConfig,
    EvaluationPipeline,
    EvaluationResult,
)
from src.evaluation.roc_analysis import bootstrap_roc_ci, plot_multi_model_roc

__all__ = [
    "EvaluationConfig",
    "EvaluationPipeline",
    "EvaluationResult",
    "ProbabilityCalibrator",
    "compute_ece",
    "evaluate_calibration",
    "bootstrap_roc_ci",
    "plot_multi_model_roc",
    "ModelBenchmark",
    "punzi_figure_of_merit",
    "signal_significance",
    "background_rejection_at_fpr",
]
