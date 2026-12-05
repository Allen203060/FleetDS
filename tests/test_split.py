import csv
import json

import pytest

from core.intake import TrainingRequest
from core.split import prepare_split


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_random_split_preserves_source_values_and_user_intent(tmp_path):
    source = tmp_path / "customers.csv"
    output = tmp_path / "run"
    write_csv(source, [
        ["customer_id", "income", "churned"],
        ["001", "N/A", "0"],
        ["002", "", "1"],
        ["003", "0100", "0"],
        ["004", "200", "1"],
        ["005", "300", "0"],
    ])
    request = TrainingRequest(
        raw_data_path=str(source),
        target_column="churned",
        user_instructions="Predict churn at the start of each month.",
    )

    prepare_split(request, output, strategy="random")

    train = read_csv(output / "train.csv")
    holdout = read_csv(output / "holdout.csv")
    manifest = json.loads((output / "run.json").read_text(encoding="utf-8"))

    assert len(train) == 4
    assert len(holdout) == 1
    assert {row["customer_id"] for row in train}.isdisjoint(
        row["customer_id"] for row in holdout
    )
    assert sorted(train + holdout, key=lambda row: row["customer_id"]) == read_csv(source)
    assert manifest["target_column"] == "churned"
    assert manifest["user_instructions"] == request.user_instructions


def test_group_split_keeps_each_customer_in_one_partition(tmp_path):
    source = tmp_path / "customers.csv"
    output = tmp_path / "run"
    write_csv(source, [
        ["customer_id", "churned"],
        ["A", "0"], ["A", "1"],
        ["B", "0"], ["B", "1"],
        ["C", "0"], ["C", "1"],
    ])

    prepare_split(
        TrainingRequest(raw_data_path=str(source), target_column="churned"),
        output,
        strategy="group",
        split_column="customer_id",
    )

    train = read_csv(output / "train.csv")
    holdout = read_csv(output / "holdout.csv")
    assert train and holdout
    assert len(train) + len(holdout) == 6
    assert {row["customer_id"] for row in train}.isdisjoint(
        row["customer_id"] for row in holdout
    )


def test_time_split_keeps_cutoff_ties_in_holdout(tmp_path):
    source = tmp_path / "customers.csv"
    output = tmp_path / "run"
    write_csv(source, [
        ["record_id", "snapshot_date", "churned"],
        ["a", "2026-01-05", "0"],
        ["b", "2026-01-01", "1"],
        ["c", "2026-01-06", "0"],
        ["d", "2026-01-02", "1"],
        ["e", "2026-01-05", "1"],
        ["f", "2026-01-03", "0"],
    ])

    prepare_split(
        TrainingRequest(raw_data_path=str(source), target_column="churned"),
        output,
        strategy="time",
        split_column="snapshot_date",
    )

    assert [row["record_id"] for row in read_csv(output / "train.csv")] == ["b", "d", "f"]
    assert [row["record_id"] for row in read_csv(output / "holdout.csv")] == ["a", "c", "e"]


@pytest.mark.parametrize("header", [
    ["customer_id", "other"],
    ["churned", "churned"],
])
def test_target_must_identify_one_column_before_writing_files(tmp_path, header):
    source = tmp_path / "customers.csv"
    output = tmp_path / "run"
    write_csv(source, [header, ["1", "0"], ["2", "1"]])

    with pytest.raises(ValueError, match="target column.*exactly once"):
        prepare_split(
            TrainingRequest(raw_data_path=str(source), target_column="churned"),
            output,
            strategy="random",
        )

    assert not output.exists()