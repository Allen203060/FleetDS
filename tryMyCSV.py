import shutil
from datetime import datetime
from pathlib import Path

from core.intake import TrainingRequest, create_initial_state
from core.profiler import DataProfiler
from core.split import prepare_split
from agents.cleaning_squad import CLEANING_CHECKLIST, build_cleaning_squad_graph

# --- 1. Configure your dataset here ---
CSV_PATH = "data/my_dataset.csv"
TARGET_COL = "churned"   # Exact column name in your CSV
STRATEGY = "random"                 # "random", "group", or "time"
SPLIT_COL = None                    # Set column name if STRATEGY is "group" or "time"
RUN_LLM_CLEANING = True            # Flip to True to run the Gemini Cleaning Squad


def main():
    # Step A: Validate request & initialize SupervisedState
    state = create_initial_state(
        raw_data_path=CSV_PATH,
        target_column=TARGET_COL,
        user_instructions="Clean training data for supervised modeling.",
    )
    request = TrainingRequest(
        raw_data_path=state["raw_data_path"],
        target_column=state["target_column"],
        user_instructions=state["user_instructions"] or None,
    )

    # Step B: Isolate holdout BEFORE any cleaning (creates a fresh timestamped folder)
    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = Path("data/runs") / run_id
    manifest = prepare_split(
        request,
        run_dir,
        strategy=STRATEGY,
        split_column=SPLIT_COL,
    )
    print(f"Split complete -> {run_dir}")
    print(f"  Train rows:   {manifest['train_rows']} ({manifest['train_path']})")
    print(f"  Holdout rows: {manifest['holdout_rows']} ({manifest['holdout_path']})")

    # Step C: Deterministic X-Ray on train.csv ONLY (holdout.csv stays untouched)
    print("\n=== TRAIN SPLIT X-RAY (BEFORE CLEANING) ===")
    print(DataProfiler.profile(manifest["train_path"]).to_markdown())

    if not RUN_LLM_CLEANING:
        print("\nSet RUN_LLM_CLEANING = True to run the Cleaning Squad on train.csv.")
        return

    # Step D: Run the autonomous Reviewer-Coder-Sandbox Cleaning Squad on train.csv
    last_approved = str(run_dir / "train_approved.csv")
    candidate = str(run_dir / "train_candidate.csv")
    shutil.copyfile(manifest["train_path"], last_approved)

    graph = build_cleaning_squad_graph()
    result = graph.invoke(
        {
            "messages": [],
            "raw_data_path": manifest["train_path"],
            "last_approved_path": last_approved,
            "candidate_path": candidate,
            "target_column": TARGET_COL,
            "checklist": {item["id"]: "pending" for item in CLEANING_CHECKLIST},
            "current_step": "",
            "step_attempts": {},
            "max_retries": 3,
            "directive": "",
            "generated_code": "",
            "execution_stdout": "",
            "execution_error": None,
            "before_profile": "",
            "after_profile": "",
            "reviewer_feedback": "",
            "approved_scripts": [],
        },
        config={"recursion_limit": 60},
    )

    print("\n=== CLEANING SQUAD LOG ===")
    for msg in result["messages"]:
        print(msg.content)

    print("\n=== CHECKLIST STATUS ===")
    for step_id, status in result["checklist"].items():
        print(f"  {step_id}: {status} (retries: {result['step_attempts'].get(step_id, 0)})")

    print("\n=== TRAIN SPLIT X-RAY (AFTER CLEANING) ===")
    print(DataProfiler.profile(last_approved).to_markdown())


if __name__ == "__main__":
    main()