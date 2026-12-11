import pytest
from core.graph import (
    build_data_fleet_graph,
    build_supervised_cleaning_graph,
    create_supervised_cleaning_state,
)
from core.state import AgentState


def test_graph_compilation():
    """Verify that the StateGraph compiles without disconnected nodes or topology errors."""
    fleet = build_data_fleet_graph()
    assert fleet is not None


def test_graph_execution_flow():
    """Verify that state passes through Explorer and Modeler nodes as expected."""
    fleet = build_data_fleet_graph()
    
    initial_state: AgentState = {
        "messages": [],
        "raw_data_path": "data/mock.csv",
        "cleaned_data_path": None,
        "target_column": None,
        "task_type": None,
        "current_agent": None,
        "generated_code": None,
        "execution_output": None,
        "execution_error": None,
        "metrics": {},
        "visualizations": [],
        "final_report": None,
    }
    
    final_state = fleet.invoke(initial_state)
    
    # Verify state updates from nodes
    assert final_state["current_agent"] == "Modeler"
    assert "r2_score" in final_state["metrics"]
    assert len(final_state["messages"]) == 2


def test_supervised_cleaning_graph_intake_and_split(tmp_path):
    """Verify intake -> split -> END path compiles and isolates train/holdout without LLM calls."""
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text(
        "age,spend,churned\n"
        "25,100,0\n"
        "30,200,1\n"
        "35,150,0\n"
        "40,300,1\n"
        "45,250,0\n",
        encoding="utf-8",
    )
    run_dir = tmp_path / "run_test"
    graph = build_supervised_cleaning_graph()
    initial_state = create_supervised_cleaning_state(
        raw_data_path=str(csv_path),
        target_column="churned",
        run_dir=run_dir,
        run_cleaning=False,
    )

    final_state = graph.invoke(initial_state)

    assert final_state["current_stage"] == "split_ready"
    assert (run_dir / "train.csv").is_file()
    assert (run_dir / "holdout.csv").is_file()
    assert (run_dir / "train_approved.csv").is_file()
    assert "Dataset X-Ray" in final_state["before_profile"]
