"""Data ingestion package for the Particle Physics Classifier."""

from src.ingestion.data_validator import HiggsValidator, validate_dataframe
from src.ingestion.etl_pipeline import DataSplits, ETLConfig, ETLPipeline
from src.ingestion.higgs_reader import FEATURE_COLUMNS, HIGGS_COLUMNS, LABEL_COLUMN, HiggsReader

__all__ = [
    "HiggsReader",
    "HIGGS_COLUMNS",
    "FEATURE_COLUMNS",
    "LABEL_COLUMN",
    "ETLPipeline",
    "ETLConfig",
    "DataSplits",
    "HiggsValidator",
    "validate_dataframe",
]
