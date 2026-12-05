"""
Standalone CLI script to validate raw or sample HIGGS CSV/parquet datasets.

Usage:
    python data/scripts/validate_data.py --filepath tests/data/sample_events.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd

from src.ingestion.data_validator import HiggsValidator
from src.ingestion.higgs_reader import HIGGS_COLUMNS


def validate_file(filepath: str | Path, max_rows: int | None = None) -> dict:
    """Load CSV/Parquet file and return HiggsValidator report dict."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, nrows=max_rows)
        if "label" not in df.columns and df.shape[1] == len(HIGGS_COLUMNS):
            df.columns = HIGGS_COLUMNS

    validator = HiggsValidator(raise_on_failure=False)
    report = validator.validation_report(df)
    report["filepath"] = str(path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate particle physics dataset")
    parser.add_argument("--filepath", type=str, default="tests/data/sample_events.csv")
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    report = validate_file(args.filepath, max_rows=args.max_rows)
    print(json.dumps(report, indent=2, default=str))
    sys.exit(0 if report.get("passed", False) else 1)


if __name__ == "__main__":
    main()
