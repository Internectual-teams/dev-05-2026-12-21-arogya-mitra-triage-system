"""PY-0002-W5-04: Data Validation Schema Enforcement

Arogya Mitra Triage System - Sahyadri Regional Hospital Network
Team: Team-gamma | Part: Data Quality & Services
Author: Jeswanth Kumar (Python Developer)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

from schema_validator import (
    SchemaValidationError,
    benchmark_validation,
    generate_sample_intake_df,
    validate_cleaned_intake,
)


def clean_intake_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw patient intake records prior to schema validation."""
    df = raw_df.copy()
    df.columns = [str(col).strip() for col in df.columns]

    string_cols = ["patient_id", "gender", "chief_complaint", "triage_level"]
    for col in string_cols:
        if col in df.columns and df[col].dtype == object:
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    if "patient_id" in df.columns:
        df = df.drop_duplicates(subset=["patient_id"], keep="first")

    return df.reset_index(drop=True)


def run_cleaning_pipeline(
    input_path: str | Path | None = None,
    output_path: str | Path = "cleaned_intake.csv",
    *,
    raw_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Execute the intake cleaning pipeline and enforce `cleaned_intake.csv` schema.

    If `validate_cleaned_intake` fails, `SchemaValidationError` is raised and the
    pipeline halts immediately without writing invalid output.
    """
    if raw_df is not None:
        source_df = raw_df
    elif input_path is not None:
        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(f"Raw intake file not found: {path}")
        source_df = pd.read_csv(path)
    else:
        source_df = generate_sample_intake_df(num_rows=10)

    cleaned_df = clean_intake_dataframe(source_df)

    # Mandatory schema gate: halts pipeline with SchemaValidationError if invalid
    validated_df = validate_cleaned_intake(cleaned_df)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    validated_df.to_csv(out_path, index=False)

    # Re-validate the persisted CSV file against the contract
    return validate_cleaned_intake(out_path)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the cleaning pipeline and 1000-row performance check."""
    parser = argparse.ArgumentParser(
        description="Arogya Mitra Triage System - Cleaned Intake Schema Validator"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional path to raw intake CSV. Uses sample data if omitted.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cleaned_intake.csv"),
        help="Output path for validated cleaned_intake.csv.",
    )
    parser.add_argument(
        "--benchmark-rows",
        type=int,
        default=1000,
        help="Number of rows to benchmark schema validation performance (default: 1000).",
    )
    args = parser.parse_args(argv)

    try:
        validated_df = run_cleaning_pipeline(
            input_path=args.input,
            output_path=args.output,
        )
        print(
            f"[PASS] Pipeline completed: {len(validated_df)} rows validated and saved to {args.output}"
        )
    except (SchemaValidationError, FileNotFoundError) as exc:
        print(f"[HALT] Pipeline halted due to validation failure:\n{exc}", file=sys.stderr)
        return 1

    perf = benchmark_validation(num_rows=args.benchmark_rows)
    print(
        f"[PERF] Validated {perf['rows_validated']} rows in {perf['elapsed_ms']} ms"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
