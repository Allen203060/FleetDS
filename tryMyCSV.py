from datetime import datetime
from pathlib import Path

from core.config import AppConfig
from core.graph import create_supervised_cleaning_state, run_supervised_cleaning_stream
from core.profiler import DataProfiler
from core.split import SplitStrategy

# --- 1. Configure your dataset here ---
CSV_PATH = "data/my_dataset.csv"
TARGET_COL = "churned"   # Exact column name in your CSV
STRATEGY: SplitStrategy = "random"  # "random", "group", or "time"
SPLIT_COL = None                    # Set column name if STRATEGY is "group" or "time"
RUN_LLM_CLEANING = True             # Flip to True to run the Gemini Cleaning Squad


def main():
    if RUN_LLM_CLEANING:
        AppConfig.validate()

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = Path(AppConfig.DATA_DIR) / "runs" / run_id

    initial_state = create_supervised_cleaning_state(
        raw_data_path=CSV_PATH,
        target_column=TARGET_COL,
        run_dir=run_dir,
        strategy=STRATEGY,
        split_column=SPLIT_COL,
        user_instructions="Clean training data for supervised modeling.",
        run_cleaning=RUN_LLM_CLEANING,
    )

    result = run_supervised_cleaning_stream(initial_state, recursion_limit=60)

    if not RUN_LLM_CLEANING:
        print("\nSet RUN_LLM_CLEANING = True to run the Cleaning Squad on train.csv.")
        return

    print("\n=== CHECKLIST STATUS ===")
    for step_id, status in result["checklist"].items():
        print(f"  {step_id}: {status} (retries: {result['step_attempts'].get(step_id, 0)})")

    print("\n=== TRAIN SPLIT X-RAY (AFTER CLEANING) ===")
    print(DataProfiler.profile(result["cleaned_data_path"]).to_markdown())


if __name__ == "__main__":
    main()