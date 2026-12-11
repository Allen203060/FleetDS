# Technical Interview Preparation: Challenges & Engineering Decisions Journal

This document records architectural challenges, significant bugs, root-cause analyses, and solutions encountered while building the Autonomous Multi-Agent Data Science Platform.

## Challenge 7: CSV Dtype Reload Trap, Pydantic Field Ordering & Hallucinated `already_clean`

### The Bug / Challenge
In `run_20261211_124234`:
1. Step `2_type_recovery` failed all 3 attempts (`skipped_max_retries`) because `reviewer_eval_node` repeatedly rejected `signup_date` for having dtype `str` instead of `datetime64`.
2. In Step `5_missing_values` attempt 2, `reviewer_eval_node` wrote *"All evaluation gates passed successfully"* inside `feedback` yet still returned `passed=False`, and on the next `reviewer_plan_node` turn hallucinated `already_clean=True`—marking Step 5 `passed` while `plan_status [CONSTANT]` remained in `train_approved.csv`.

### The Root Cause / Trade-off
1. **CSV Persistence Loses In-Memory Dtypes:** Calling `pd.to_datetime()` in a cleaning script converts `signup_date` in memory, but `df.to_csv()` serializes plain text and `DataProfiler` reloads CSVs via `pd.read_csv()`, where date strings always come back as `str`.
2. **Autoregressive Pydantic Field Ordering:** Placing `passed: bool` *before* `feedback: str` in `ReviewerVerdict` forced the LLM to commit to `False` before reasoning through the metrics.
3. **Unchecked LLM `already_clean` Flag:** `reviewer_plan_node` trusted `decision.already_clean` without cross-checking deterministic `DatasetProfile` metrics.

### The Solution
1. Updated `2_type_recovery` rules and eval gate in `agents/cleaning_squad.py` to standardize dates as ISO `'YYYY-MM-DD'` strings via `pd.to_datetime` without rejecting `str` dtype on CSV reload.
2. Reordered `ReviewerVerdict` (`feedback` before `passed`) and `ReviewerDirective` (`directive` before `already_clean`) so reasoning precedes boolean commitment.
3. Added `_deterministic_step_blockers()` to deterministically block false `already_clean=True` in `reviewer_plan_node` and false `passed=True` in `reviewer_eval_node` whenever `DataProfiler` metrics prove a gate is still unmet.

---

## Challenge 6: Fixed-Sampling `UserWarning` Spam, Eval Blindness & Cross-Step Feedback Bleed

### The Bug / Challenge
During the first end-to-end Google AI Studio run (`tryMyCSV.py` -> `run_20261211_122232`):
1. `langchain_google_genai` emitted `UserWarning: Model 'gemini-3.5-flash-lite' uses fixed sampling defaults; the sampling parameter(s) temperature will be ignored.` on every node call (~20+ times, looking like an infinite loop while the graph iterated).
2. Step `5_missing_values` hit `skipped_max_retries` (`3` retries), and its rejection feedback (`"The constant column 'plan_status' was not removed..."`) leaked into Step `6_outlier_sanity`, causing Step 6 Attempt 1 to drop `plan_status` and then get rejected by Step 6 Eval for doing so.
3. `reviewer_eval_node` rejected Step 5 for increasing columns from `8` to `9` via `{col}_is_missing` indicators even though Step 5's own rules required them.

### The Root Cause / Trade-off
1. `gemini-3.5-*` and `gemini-4-*` models reject/ignore custom `temperature` values in `langchain-google-genai`, so passing `temperature=0.0` in `_get_llm()` triggered a warning on every single node invocation.
2. `reviewer_plan_node` did not reset `reviewer_feedback`, `execution_error`, or `generated_code` when advancing to a new `next_step_id`, so stale feedback from a skipped step polluted the next step's planner and coder prompts.
3. `reviewer_eval_node` only received `eval_gate`, `before_profile`, `after_profile`, and `execution_stdout`—it never saw `step_spec['rules']` or `state['directive']`—and Step 5's `'unknown'` categorical fill conflicted with `DataProfiler.SENTINEL_STRINGS`.

### The Solution
Updated `agents/cleaning_squad.py`:
1. In `_get_llm()`, omitted `temperature` when `DEFAULT_MODEL` starts with `gemini-3.5` or `gemini-4`.
2. In `reviewer_plan_node()`, detected `is_new_step = next_step_id != state.get("current_step")` and cleared `reviewer_feedback`, `execution_error`, and `generated_code` on step transitions.
3. In `reviewer_eval_node()`, included `step_spec['rules']` and `state['directive']` in the audit prompt, and updated `5_missing_values` rules/eval gate to clarify indicator column additions and impute with mode or `'missing'` instead of `'unknown'`.

---

## Challenge 5: GCP Vertex AI Trial Gate vs. Google AI Studio Pivot

### The Bug / Challenge
Running `cleaning_squad.py` against GCP Vertex AI hit two consecutive roadblocks on the un-upgraded GCP Free Trial (`eminent-tesla-472406-k1`):
1. `gemini-2.5-*` models returned `404` after retirement.
2. `gemini-3.5-flash-lite` returned `403` (`"Access requires an eligible paid billing account"`).

### The Root Cause / Trade-off
In `langchain-google-genai` 4.x (backed by the unified `google-genai` SDK), the same `ChatGoogleGenerativeAI` class routes either to Vertex AI (requiring GCP IAM/billing and `GOOGLE_GENAI_USE_VERTEXAI=true`) or to the Gemini Developer API (Google AI Studio, authenticated solely via `GOOGLE_API_KEY`). Google AI Studio provides a Free Tier for both `gemini-3.5-flash-lite` and `gemini-4-hydrogen` with full structured output support, avoiding GCP billing friction during prototyping.

### The Solution
Scrapped the GCP Vertex AI configuration (`USE_VERTEXAI`, `GCP_PROJECT_ID`, `GCP_LOCATION`) in `core/config.py` and the `vertexai=True` branch in `agents/cleaning_squad.py` (`_get_llm`), added `os.environ.pop("GOOGLE_GENAI_USE_VERTEXAI", None)` so stray shell env vars cannot redirect the `google-genai` SDK back to Vertex AI, and standardized on `GOOGLE_API_KEY` with `DEFAULT_MODEL = "gemini-3.5-flash-lite"`.

---

## Challenge 4: `ValueError: contents are required.` in `langchain-google-genai` / `google-genai` SDK

### The Bug / Challenge
When running `cleaning_squad.py` against Vertex AI (`gemini-2.5-flash-lite`), `reviewer_plan_node` crashed with:
```text
File ".../google/genai/_transformers.py", line 477, in t_contents
    raise ValueError('contents are required.')
ValueError: contents are required.
During task with name 'reviewer_plan'
```

### The Root Cause / Trade-off
In `langchain-google-genai` 4.x (backed by the unified `google-genai` SDK), `SystemMessage` objects are extracted into `config.system_instruction`, while `HumanMessage` / `AIMessage` objects populate the `contents` array. Calling `llm.invoke([SystemMessage(content=prompt)])` without at least one `HumanMessage` leaves `contents` empty, which `google.genai` rejects.

### The Solution
Updated both `reviewer_plan_node` and `reviewer_eval_node` in `agents/cleaning_squad.py` to pass `[SystemMessage(content=...), HumanMessage(content=...)]`, separating the static Lead Data Scientist role instruction (`SystemMessage`) from the dynamic dataset X-Ray and evaluation payload (`HumanMessage`).

---

## Challenge 3: CSV Parsing Removed Sentinel Evidence Before Profiling

### The Bug / Challenge
On 2026-11-24, the user reported 18 passing tests and one profiler failure. Two literal `N/A` values were expected to produce `sentinel_hits == 2`, but the profile reported zero sentinels and two nulls.

### The Root Cause / Trade-off
`pandas.read_csv` interprets common missing-value strings such as `N/A` as nulls by default. The profiler then calls `dropna()` before counting sentinel strings, so those original tokens have already disappeared. A raw-data profiler needs an explicit parsing policy to retain this evidence.

### The Solution
Prepared a manual replacement for `DataProfiler.load_csv_safely` using `keep_default_na=False` and `na_values=[""]` in both encoding paths. This preserves textual sentinels while counting empty CSV fields as nulls. Proposed regression coverage exercises UTF-8 and Latin-1 inputs containing both textual sentinels and an empty field.

### Verification Status
Fix and regression tests supplied in chat for manual application. A fresh test result is pending. Under this policy, textual sentinels contribute to sentinel counts, while empty fields contribute to null counts. Candidate sentinel values still require interpretation before cleaning.

---

## Challenge 1: Python Module Resolution & Test Discovery Failure (`pytest`)

### The Bug / Challenge
When executing `pytest -v` from the project root (`/home/allen20306/allen/ADEP`), `pytest` terminated abruptly during the collection phase with:
```text
ModuleNotFoundError: No module named 'core'
```
The application executed without issue when run via `python main.py`, but automated unit tests inside `tests/` could not resolve internal application packages (`core.executor`, `core.graph`).

### The Root Cause / Trade-off
* **`sys.path` Entry Point Differences:** When running a script directly via `python path/to/script.py`, the Python interpreter automatically prepends the directory containing the script to `sys.path`.
* In contrast, when the `pytest` CLI runner executes as a standalone binary in `.venv/bin/pytest`, it does not automatically inject the current working directory into `sys.path` unless explicitly instructed.
* Because `tests/` is a separate subdirectory, Python attempted to resolve `core` relative to the Python standard library and `.venv/site-packages`, failing to recognize the project root as a root package directory.

### The Solution
* **Root Configuration (`pytest.ini`):** Configured standard test runner discovery settings by introducing a `pytest.ini` configuration file with:
  ```ini
  [pytest]
  pythonpath = .
  testpaths = tests
  ```
* **Why this approach?** Adding `pythonpath = .` explicitly instructs `pytest`'s import engine to prepend the workspace root directory to `sys.path` across all environments, IDE extensions, and CI/CD pipelines, avoiding brittle manual hacks like `sys.path.append(os.path.abspath(".."))` inside test files.

---

## Challenge 2: Unconditional Preamble Dependency & Sandbox Isolation Failure

### The Bug / Challenge
During unit testing of `CodeExecutor`, tests for basic standard output (`test_successful_execution`) and timeouts (`test_timeout_protection`) failed unexpectedly with:
```text
ModuleNotFoundError: No module named 'matplotlib'
```
Even simple commands like `print('Hello')` failed to run inside the execution sandbox.

### The Root Cause / Trade-off
* **Hardcoded Preamble Injection:** To prevent desktop GUI windows from freezing the application during agent plotting, `CodeExecutor` prepended an unconditional `import matplotlib; matplotlib.use('Agg')` to **every single script** before sending it to the Python subprocess.
* When `matplotlib` was missing from the virtual environment, this premature import crashed the entire execution sandbox before the agent's actual code could even start, violating the principle of least dependency.

### The Solution
1. **Defensive Preamble Wrapping:** Modified `CodeExecutor.execute()` to wrap the headless graphics configuration in a graceful `try...except ImportError` block. If `matplotlib` is installed, it safely sets `'Agg'`; if not, the sandbox continues running non-graphical code without crashing.
2. **Explicit Dependency Tracking:** Added `matplotlib` to `requirements.txt` to guarantee visualization support for the data science fleet.
