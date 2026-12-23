"""PY-0002-W5-02: Implement Robust Data Cleaning Pipeline"""

from pathlib import Path

from data_service.cleaner import run_cleaning_pipeline


def main():
    input_path = Path("raw_intake.csv")
    output_path = Path("cleaned_intake.csv")
    cleaned_df = run_cleaning_pipeline(input_path, output_path)
    print(f"PY-0002-W5-02: Cleaned {len(cleaned_df)} records -> {output_path}")


if __name__ == "__main__":
    main()
