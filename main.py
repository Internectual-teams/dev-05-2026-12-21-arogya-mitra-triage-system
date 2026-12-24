"""PY-0002-W5-01: Create Patient Dataset with Noise."""

import csv
from collections import Counter

from data_service.generator import DEFAULT_OUTPUT_PATH, generate_raw_intake_csv


def main() -> None:
    """Generate data_service/raw_intake.csv and print a dataset quality summary."""
    output_path = generate_raw_intake_csv(DEFAULT_OUTPUT_PATH)

    with output_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    row_tuples = [tuple(row.items()) for row in rows]
    duplicate_count = sum(count - 1 for count in Counter(row_tuples).values() if count > 1)
    missing_symptoms = sum(1 for row in rows if not row["symptoms"].strip())
    malformed_ages = sum(1 for row in rows if not row["age"].isdigit())

    print(f"Generated {len(rows)} rows at {output_path}")
    print(f"  - Exact duplicate rows : {duplicate_count}")
    print(f"  - Missing symptoms     : {missing_symptoms}")
    print(f"  - Malformed age values : {malformed_ages}")


if __name__ == "__main__":
    main()
