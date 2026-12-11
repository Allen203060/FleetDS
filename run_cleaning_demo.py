import os
import shutil
import pandas as pd
import argparse
import json
import tempfile
from pathlib import Path
from core.config import AppConfig
from core.profiler import DataProfiler
from agents.cleaning_squad import CLEANING_CHECKLIST, build_cleaning_squad_graph


def create_messy_dataset(path: str):
    """Creates a synthetic dirty CSV exercising every item in the cleaning checklist."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame({
        "Unnamed: 0": [0, 1, 2, 3, 4, 5, 6, 6, 7],
        " Customer Age ": [28, 35, -5, 42, "N/A", 29, 31, 31, 220],
        "Total Price($)": ["$1,200.50", "$850.00", "$450.25", "?", "$2,100.00", "$600.00", "$999,999.00", "$999,999.00", "$710.00"],
        "Category": ["Electronics ", "electronics", "HOME", "Home ", "ELECTRONICS", "home", "Clothing", "Clothing", None],
        "Constant_Flag": ["ACTIVE"] * 9,
        "Churned": [0, 1, 0, 1, 0, None, 1, 1, 0],
    })
    df.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(
        description="Run the cleaning demo or clean an existing supervised split."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Folder containing train.csv and run.json from run_supervised.py",
    )
    args = parser.parse_args()

    if args.run_dir is None:
        raw_path = os.path.join(AppConfig.DATA_DIR, "messy_sales.csv")
        working_dir = os.path.join(AppConfig.DATA_DIR, "cleaning_workspace")
        os.makedirs(working_dir, exist_ok=True)
        create_messy_dataset(raw_path)
        target_column = "Churned"
    else:
        run_dir = args.run_dir.expanduser().resolve()
        train_path = run_dir / "train.csv"

        if not train_path.is_file():
            parser.error(f"Could not find the training split at {train_path}")

        try:
            manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
            target_column = manifest["target_column"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"Could not read the target from run.json: {error}")

        if not isinstance(target_column, str) or not target_column.strip():
            parser.error("run.json must contain a non-empty target_column")

        raw_path = str(train_path)
        working_dir = tempfile.mkdtemp(prefix="cleaning-", dir=run_dir)

    last_approved = os.path.join(working_dir, "approved_snapshot.csv")
    candidate = os.path.join(working_dir, "candidate_snapshot.csv")
    shutil.copyfile(raw_path, last_approved)

    print("\n=== INITIAL RAW DATASET X-RAY ===")
    print(DataProfiler.profile(raw_path).to_markdown())

    graph = build_cleaning_squad_graph()
    initial_state = {
        "messages": [],
        "raw_data_path": raw_path,
        "last_approved_path": last_approved,
        "candidate_path": candidate,
        "target_column": target_column,        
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
    }

    print("\n=== RUNNING AUTONOMOUS CLEANING SQUAD ===")
    final_state = graph.invoke(initial_state, config={"recursion_limit": 60})

    for msg in final_state["messages"]:
        print(msg.content)

    print("\n=== FINAL CHECKLIST STATUS ===")
    for step_id, status in final_state["checklist"].items():
        print(f"  {step_id}: {status} (retries: {final_state['step_attempts'].get(step_id, 0)})")

    print("\n=== FINAL CLEANED DATASET X-RAY ===")
    print(DataProfiler.profile(last_approved).to_markdown())
    print(f"\nLast approved CSV: {last_approved}")


if __name__ == "__main__":
    main()
