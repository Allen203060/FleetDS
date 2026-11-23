import pytest
from pydantic import ValidationError

from core.intake import TrainingRequest, create_initial_state


@pytest.mark.parametrize("field", ["raw_data_path", "target_column"])
def test_required_fields_cannot_be_omitted(field):
    values = {
        "raw_data_path": "data/customers.csv",
        "target_column": "churned",
    }
    del values[field]

    with pytest.raises(ValidationError):
        TrainingRequest(**values)


@pytest.mark.parametrize("field", ["raw_data_path", "target_column"])
@pytest.mark.parametrize("invalid_value", [None, "", "   ", 123])
def test_required_fields_reject_invalid_values(field, invalid_value):
    values = {
        "raw_data_path": "data/customers.csv",
        "target_column": "churned",
    }
    values[field] = invalid_value

    with pytest.raises(ValidationError):
        TrainingRequest(**values)


def test_instructions_are_optional_and_column_name_is_preserved():
    state = create_initial_state(
        raw_data_path="data/customers.csv",
        target_column=" churned ",
    )

    assert state["user_instructions"] == ""
    assert state["target_column"] == " churned "
    assert state["run_status"] == "pending"


def test_runs_have_independent_mutable_state():
    first = create_initial_state("data/first.csv", "churned")
    second = create_initial_state("data/second.csv", "churned")

    first["metrics"]["example_score"] = 0.8
    first["visualizations"].append("first_plot.png")

    assert second["metrics"] == {}
    assert second["visualizations"] == []
    assert first["messages"] is not second["messages"]