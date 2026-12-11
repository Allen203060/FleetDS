import operator
import shutil
from pathlib import Path
from typing import Annotated, Any, Dict, List, Optional

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from agents.cleaning_squad import CLEANING_CHECKLIST, build_cleaning_squad_graph
from agents.stubs import explorer_agent_node, modeler_agent_node
from core.intake import TrainingRequest, create_initial_state
from core.profiler import DataProfiler
from core.split import SplitStrategy, prepare_split
from core.state import AgentState, SupervisedState


class SupervisedCleaningState(SupervisedState):
    """Top-level LangGraph state wiring intake -> split -> Cleaning Squad subgraph."""

    run_dir: str
    strategy: str
    split_column: Optional[str]
    run_cleaning: bool
    train_path: str
    holdout_path: str
    last_approved_path: str
    candidate_path: str
    checklist: Dict[str, str]
    current_step: str
    step_attempts: Dict[str, int]
    max_retries: int
    directive: str
    execution_stdout: str
    before_profile: str
    after_profile: str
    reviewer_feedback: str
    approved_scripts: Annotated[List[str], operator.add]


def build_data_fleet_graph():
    """
    Assembles the Phase 1 stub StateGraph.
    Connects nodes in the data science lifecycle: START -> Explorer -> Modeler -> END.
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("explorer", explorer_agent_node)
    workflow.add_node("modeler", modeler_agent_node)

    workflow.add_edge(START, "explorer")
    workflow.add_edge("explorer", "modeler")
    workflow.add_edge("modeler", END)

    return workflow.compile()


def _intake_node(state: SupervisedCleaningState) -> dict:
    """Validate the training request via core.intake before touching data."""
    request = TrainingRequest(
        raw_data_path=state["raw_data_path"],
        target_column=state["target_column"],
        user_instructions=state.get("user_instructions") or None,
    )
    return {
        "current_agent": "Intake",
        "current_stage": "intake",
        "run_status": "running",
        "messages": [
            AIMessage(
                content=(
                    f"[Intake] Validated '{request.raw_data_path}' "
                    f"for target '{request.target_column}'."
                )
            )
        ],
    }


def _split_node(state: SupervisedCleaningState) -> dict:
    """Isolate holdout via core.split and profile train.csv via core.profiler."""
    request = TrainingRequest(
        raw_data_path=state["raw_data_path"],
        target_column=state["target_column"],
        user_instructions=state.get("user_instructions") or None,
    )
    run_dir = Path(state["run_dir"])
    manifest = prepare_split(
        request,
        run_dir,
        strategy=state["strategy"],  # type: ignore[arg-type]
        split_column=state.get("split_column"),
    )

    last_approved = str(run_dir / "train_approved.csv")
    candidate = str(run_dir / "train_candidate.csv")
    shutil.copyfile(manifest["train_path"], last_approved)

    before_profile = DataProfiler.profile(manifest["train_path"]).to_markdown()
    return {
        "current_agent": "Split",
        "current_stage": "split_ready",
        "train_path": manifest["train_path"],
        "holdout_path": manifest["holdout_path"],
        "last_approved_path": last_approved,
        "candidate_path": candidate,
        "cleaned_data_path": last_approved,
        "before_profile": before_profile,
        "checklist": {item["id"]: "pending" for item in CLEANING_CHECKLIST},
        "current_step": "",
        "step_attempts": {},
        "messages": [
            AIMessage(
                content=(
                    f"[Split] {state['strategy']} split -> {run_dir} | "
                    f"Train: {manifest['train_rows']} rows, "
                    f"Holdout: {manifest['holdout_rows']} rows (isolated)."
                )
            )
        ],
    }


def _route_after_split(state: SupervisedCleaningState) -> str:
    if state.get("run_cleaning", True):
        return "cleaning_squad"
    return END


def _finalize_node(state: SupervisedCleaningState) -> dict:
    """Record final cleaning summary and mark the supervised run completed."""
    return {
        "current_agent": "CleaningSquad",
        "current_stage": "cleaned",
        "run_status": "completed",
        "metrics": {
            "checklist": state.get("checklist", {}),
            "step_attempts": state.get("step_attempts", {}),
        },
        "messages": [
            AIMessage(
                content=f"[Pipeline] Cleaning finished -> {state.get('cleaned_data_path')}"
            )
        ],
    }


def build_supervised_cleaning_graph():
    """
    Compiles the LangGraph supervised pipeline:
    START -> intake -> split -> cleaning_squad (Reviewer/Coder/Sandbox/Reviewer) -> finalize -> END.
    """
    workflow = StateGraph(SupervisedCleaningState)

    workflow.add_node("intake", _intake_node)
    workflow.add_node("split", _split_node)
    workflow.add_node("cleaning_squad", build_cleaning_squad_graph())
    workflow.add_node("finalize", _finalize_node)

    workflow.add_edge(START, "intake")
    workflow.add_edge("intake", "split")
    workflow.add_conditional_edges(
        "split",
        _route_after_split,
        {"cleaning_squad": "cleaning_squad", END: END},
    )
    workflow.add_edge("cleaning_squad", "finalize")
    workflow.add_edge("finalize", END)

    return workflow.compile()


def create_supervised_cleaning_state(
    raw_data_path: str,
    target_column: str,
    run_dir: Path,
    *,
    strategy: SplitStrategy = "random",
    split_column: Optional[str] = None,
    user_instructions: Optional[str] = None,
    run_cleaning: bool = True,
    max_retries: int = 3,
) -> SupervisedCleaningState:
    """Create initial LangGraph state combining core.intake and Cleaning Squad defaults."""
    base_state = create_initial_state(
        raw_data_path=raw_data_path,
        target_column=target_column,
        user_instructions=user_instructions,
    )
    return {
        **base_state,
        "run_dir": str(run_dir),
        "strategy": strategy,
        "split_column": split_column,
        "run_cleaning": run_cleaning,
        "train_path": "",
        "holdout_path": "",
        "last_approved_path": "",
        "candidate_path": "",
        "checklist": {item["id"]: "pending" for item in CLEANING_CHECKLIST},
        "current_step": "",
        "step_attempts": {},
        "max_retries": max_retries,
        "directive": "",
        "execution_stdout": "",
        "before_profile": "",
        "after_profile": "",
        "reviewer_feedback": "",
        "approved_scripts": [],
    }


def run_supervised_cleaning_stream(
    initial_state: SupervisedCleaningState,
    recursion_limit: int = 60,
) -> Dict[str, Any]:
    """Stream parent graph and Cleaning Squad subgraph updates live to stdout."""
    graph = build_supervised_cleaning_graph()
    summary: Dict[str, Any] = {
        "train_path": initial_state.get("train_path", ""),
        "holdout_path": initial_state.get("holdout_path", ""),
        "cleaned_data_path": initial_state.get("cleaned_data_path"),
        "before_profile": initial_state.get("before_profile", ""),
        "checklist": dict(initial_state.get("checklist", {})),
        "step_attempts": dict(initial_state.get("step_attempts", {})),
        "approved_scripts": list(initial_state.get("approved_scripts", [])),
    }

    for namespace, chunk in graph.stream(
        initial_state,
        config={"recursion_limit": recursion_limit},
        stream_mode="updates",
        subgraphs=True,
    ):
        for node_name, update in chunk.items():
            if not isinstance(update, dict):
                continue

            # Stream messages from root nodes and inner Cleaning Squad nodes once (skip parent rollup).
            if not (namespace == () and node_name == "cleaning_squad"):
                for msg in update.get("messages", []):
                    print(msg.content, flush=True)

            if node_name == "split":
                for key in ("train_path", "holdout_path", "cleaned_data_path", "before_profile"):
                    if key in update:
                        summary[key] = update[key]
                if update.get("before_profile"):
                    print("\n=== TRAIN SPLIT X-RAY (BEFORE CLEANING) ===", flush=True)
                    print(update["before_profile"], flush=True)
                    if initial_state.get("run_cleaning", True):
                        print("\n=== CLEANING SQUAD LOG (LIVE) ===", flush=True)

            if "checklist" in update:
                summary["checklist"] = update["checklist"]
            if "step_attempts" in update:
                summary["step_attempts"] = update["step_attempts"]
            if namespace != () and "approved_scripts" in update:
                summary["approved_scripts"].extend(update["approved_scripts"])

    return summary
