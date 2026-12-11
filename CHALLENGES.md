# Technical Interview Preparation: Challenges & Engineering Decisions Journal

This document records architectural challenges, significant bugs, root-cause analyses, and solutions encountered while building the Autonomous Multi-Agent Data Science Platform.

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
