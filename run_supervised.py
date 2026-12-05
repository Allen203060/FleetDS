import argparse
import csv
from pathlib import Path

from core.intake import TrainingRequest
from core.split import prepare_split


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a supervised dataset and split it before preprocessing."
    )
    parser.add_argument("dataset", help="Path to the input CSV")
    parser.add_argument("--target", required=True, help="Exact target header")
    parser.add_argument("--instructions", help="Optional prediction objective or constraints")
    parser.add_argument("--output", required=True, type=Path, help="New run directory")

    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument("--random-split", action="store_true", help="Split independent rows")
    split.add_argument("--group-column", help="Keep each group entirely in one partition")
    split.add_argument("--time-column", help="Reserve the latest timestamps for holdout")

    args = parser.parse_args()
    if args.time_column is not None:
        strategy, split_column = "time", args.time_column
    elif args.group_column is not None:
        strategy, split_column = "group", args.group_column
    else:
        strategy, split_column = "random", None

    try:
        request = TrainingRequest(
            raw_data_path=args.dataset,
            target_column=args.target,
            user_instructions=args.instructions,
        )
        print(f"[Intake] Reading {request.raw_data_path} for target {request.target_column!r}.")
        result = prepare_split(
            request, args.output, strategy=strategy, split_column=split_column
        )
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"[Intake] {error}\n")

    print(
        f"[Split] {strategy} split saved. "
        f"{result['train_rows']} training rows, {result['holdout_rows']} holdout rows."
    )
    print(f"[Export] Saved train.csv, holdout.csv, and run.json in {args.output}.")


if __name__ == "__main__":
    main()