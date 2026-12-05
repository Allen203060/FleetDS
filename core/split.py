import csv
import json
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from shutil import rmtree
from typing import Literal

from sklearn.model_selection import GroupShuffleSplit, train_test_split

from core.intake import TrainingRequest


SplitStrategy = Literal["random", "group", "time"]
HOLDOUT_FRACTION = 0.20
RANDOM_SEED = 42


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    """Read the CSV cells as text so splitting preserves their values."""
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            with path.open(encoding=encoding, newline="") as file:
                reader = csv.reader(file, strict=True)
                header = next(reader, [])
                rows = []
                for row in reader:
                    if not row:
                        continue
                    if len(row) != len(header):
                        raise ValueError(
                            f"CSV record ending on line {reader.line_num} has "
                            f"{len(row)} fields, expected {len(header)}."
                        )
                    rows.append(row)
        except UnicodeDecodeError:
            continue

        if not header:
            raise ValueError("The CSV needs a header row.")
        if len(rows) < 2:
            raise ValueError("The CSV needs at least two data rows.")
        return header, rows

    raise ValueError(f"Could not decode CSV: {path}")


def _column_index(header: list[str], name: str, role: str) -> int:
    if header.count(name) != 1:
        raise ValueError(f"The {role} column {name!r} must appear exactly once.")
    return header.index(name)


def _timestamp(value: str, column: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(
            f"Time column {column!r} needs ISO dates or timestamps, "
            f"such as '2026-01-05'. Found {value!r}."
        ) from error

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def prepare_split(
    request: TrainingRequest,
    output_dir: Path,
    *,
    strategy: SplitStrategy,
    split_column: str | None = None,
) -> dict:
    """Save raw train and holdout partitions and their run manifest."""
    source = Path(request.raw_data_path).expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    header, rows = _read_csv(source)
    _column_index(header, request.target_column, "target")
    indices = list(range(len(rows)))
    cutoff = None

    if strategy == "random":
        if split_column is not None:
            raise ValueError("A random split takes no split column.")
        train, holdout = train_test_split(
            indices, test_size=HOLDOUT_FRACTION, random_state=RANDOM_SEED
        )
    else:
        if strategy not in ("group", "time"):
            raise ValueError(f"Unknown split strategy: {strategy!r}.")
        if split_column is None:
            raise ValueError(f"A {strategy} split needs a split column.")
        if split_column == request.target_column:
            raise ValueError("Choose a split column distinct from the target.")

        column_index = _column_index(header, split_column, "split")
        values = [row[column_index] for row in rows]

        if strategy == "group":
            if any(not value.strip() for value in values) or len(set(values)) < 2:
                raise ValueError(
                    "The group column needs at least two distinct groups "
                    "and a group value on every row."
                )
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=HOLDOUT_FRACTION, random_state=RANDOM_SEED
            )
            train, holdout = next(splitter.split(indices, groups=values))
        else:
            timestamps = [_timestamp(value, split_column) for value in values]
            holdout_size = ceil(len(rows) * HOLDOUT_FRACTION)
            cutoff = sorted(timestamps)[-holdout_size]
            train = [index for index in indices if timestamps[index] < cutoff]
            holdout = [index for index in indices if timestamps[index] >= cutoff]

    if len(train) == 0 or len(holdout) == 0:
        raise ValueError("The split needs rows in both training and holdout.")

    train_path = output_dir / "train.csv"
    holdout_path = output_dir / "holdout.csv"
    manifest = {
        "raw_data_path": str(source),
        "target_column": request.target_column,
        "user_instructions": request.user_instructions,
        "strategy": strategy,
        "split_column": split_column,
        "time_cutoff": cutoff.isoformat() if cutoff is not None else None,
        "requested_holdout_fraction": HOLDOUT_FRACTION,
        "train_rows": len(train),
        "holdout_rows": len(holdout),
        "train_path": str(train_path),
        "holdout_path": str(holdout_path),
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    try:
        for path, partition in ((train_path, train), (holdout_path, holdout)):
            with path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(header)
                writer.writerows(rows[index] for index in sorted(partition))
        (output_dir / "run.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, csv.Error):
        rmtree(output_dir, ignore_errors=True)
        raise

    return manifest