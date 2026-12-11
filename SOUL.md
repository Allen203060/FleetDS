# Project Soul: LangChain / LangGraph Multi-Agent RAG & Data Fleet

## Handoff Checkpoint — 2026-12-11

- **Implemented & Verified:** `core/intake.py`, `core/split.py`, `core/profiler.py`, `core/executor.py`, `agents/cleaning_squad.py`, and `tryMyCSV.py` (with `tests/test_intake.py`, `tests/test_split.py`, `tests/test_profiler.py`, `tests/test_executor.py`, `tests/test_graph.py`).
- **Dual-Mode LLM Config:** `core/config.py` and `agents/cleaning_squad.py` (`_get_llm`) updated to support both GCP Vertex AI (`GOOGLE_GENAI_USE_VERTEXAI=true`) and Gemini Developer API (`GOOGLE_API_KEY`). Fixed `google-genai` `ValueError: contents are required.` by passing both `SystemMessage` and `HumanMessage` in `reviewer_plan_node` and `reviewer_eval_node` (logged in `CHALLENGES.md` Challenge 4).
- **Current Blocker (GCP Trial Billing):** Vertex AI `gemini-2.5-*` was retired (Oct 2026 -> `404`), and `gemini-3.5-flash-lite` requires an upgraded paid billing account (`403` on un-upgraded Free Trial). Options: upgrade GCP billing (uses remaining \$300 credits), test a Model Garden serverless MaaS model, or use an AI Studio `GOOGLE_API_KEY`.
- **Next Steps:** Resolve LLM provider access in `.env`, run `tryMyCSV.py` with `RUN_LLM_CLEANING = True` end-to-end, then wire `intake -> split -> cleaning_squad` into the main graph and build Squad 2 (EDA) & Squad 3 (Modeling).

## Supervised Preparation Checkpoint — 2026-12-01

- Agreed workflow: validate dataset and target, choose a split, then isolate the holdout before cleaning, EDA, feature selection, or fitting preprocessing. Augmentation, when warranted, applies to training only.
- Deliverables: cleaned dataset splits, EDA and decision report, and reusable fitted preprocessing. The optional natural-language prompt supplies business context and prediction-time constraints.
- The orchestrator delegates bounded tasks to the coder. The reviewer accepts results, requests a retry, or returns the task for replanning. Terminal progress reflects recorded outcomes. Explain consequential decisions before asking the user; skip an optional change if uncertainty remains and pause when a valid run requires their answer.
- A separate question workflow can inspect approved training snapshots and recorded evidence, run read-only checks, and route requests for changes to the orchestrator.
- First manual handoff: a CSV split stage, terminal entry point, and focused tests. Delivery is in chat. Application and execution remain pending.

## Validation Checkpoint — 2026-11-24

- User-reported test result: 18 passed, 1 failed in `test_profiler_detects_dirty_data`.
- Root cause identified in the CSV loader: pandas converts literal `N/A` to null before sentinel detection.
- Prepared a manual loader fix that preserves textual sentinels and treats empty fields as nulls, plus regression tests for UTF-8 and Latin-1. Application and rerun pending.
- Recorded the diagnosis and parsing trade-off in `CHALLENGES.md`.

## Supervised Learning Checkpoint — 2026-11-23

- Follow `.agents/rules/assistantrules.md` for every request. Application code and terminal execution use manual handoff. Maintain permitted project notes directly.
- Product requirement: dataset plus a required target column and optional natural-language instructions, with progress updates and a reusable trained pipeline as the eventual output.
- First increment prepared in chat: validated request fields, a supervised extension of `AgentState`, a state initializer, and focused tests. Status: awaiting manual application and test execution.
- Request validation checks required values and types. Dataset readability, target existence, label suitability, task inference, and graph integration remain upcoming intake work.
- Existing profiler and cleaning squad code are present. The older Phase 2 checklist below predates that implementation. Model training remains a stub in the top-level graph.
- Proposed evaluation design: reserve evaluation data before fitting learned preprocessing, compare candidates on validation results, and export preprocessing with the selected model.
- Documentation source: official LangGraph and Pydantic documentation. The requested `docs-langchain` MCP server was unavailable in this session.

## 🏗️ Core Architecture & Agent Sync
This document serves as the central memory system for human-agent collaboration and synchronization across developer workstreams.

### Core Development Directive
* **Continuous Unit Testing & TDD:** Every newly introduced agent, tool, or graph edge must be accompanied by automated unit tests in `tests/`. No feature is considered complete until all unit tests pass with zero regressions.

### Work Division & Foundation Phase
* **Phase 1 (Foundational Backbone - COMPLETED ✅):** 
  - Standardized directory architecture (`/core`, `/agents`, `/data`, `/theory_concepts`, `/tests`).
  - Centralized LangGraph `AgentState` schema (`core/state.py`).
  - Environment and runtime configuration with LangSmith telemetry (`core/config.py`).
  - Base agent node stubs (`agents/stubs.py`).
  - Subprocess Code Execution Engine with `@traceable` telemetry and defensive headless plotting (`core/executor.py`).
  - Core LangGraph workflow compilation (`core/graph.py`).
  - Full unit test suite with `pytest` (`tests/test_executor.py`, `tests/test_graph.py`) — **6/6 tests passing**.
* **Phase 2 (Hierarchical Squad Architecture):**
  - **Orchestrator (Top-Level):** Macro-level workflow director coordinating specialized agent squads.
  - **Squad Pattern (Triad Loop):** Each squad operates in a self-healing cyclic LangGraph subgraph (Lead Reviewer/Checklist Owner ↔ Coder ↔ Deterministic Sandbox/Profiler) with per-task iteration caps and snapshot rollback.
  - **Squad 1 (Initial Data Cleaning & Profiling):** Deterministic X-Ray Profiler + 7-Step Cleaning Checklist (`core/profiler.py`, `agents/cleaning_squad.py`).
  - **Squad 2+ (EDA, Feature Engineering, Modeling, Storytelling):** Subsequent specialized squads built on the same verified subgraph pattern.

---

## 📜 Integration Contracts (Observability & Testing)
- **Test Discovery:** Configured via `pytest.ini` with `pythonpath = .`.
- **Sandbox Resilience:** `CodeExecutor.execute` safely handles missing GUI libraries via defensive try/except wrappers.
- **LangSmith Tracing:** Configured via `AppConfig` and native environment variables (`LANGCHAIN_TRACING_V2=true`).
- **Test Suite Status:** 6 passed in 2.47s.

---

## 📈 Current Progress

### Phase 1: Foundation (Completed ✅)
- [x] Initialized architecture plan and sync protocol in `SOUL.md`.
- [x] Formulated foundational `AgentState` design for LangGraph (`core/state.py`).
- [x] Created `core/config.py`.
- [x] Created `core/executor.py`.
- [x] Created `core/graph.py`.
- [x] Created `pytest.ini`.
- [x] Created unit test suite in `tests/`.
- [x] Fixed matplotlib dependency & verified 6/6 tests passing.

### Phase 2: Hierarchical Squad Development (In Progress)
- [x] Locked in Hierarchical Squad Triad Architecture (Lead Reviewer ↔ Coder ↔ Deterministic Profiler/Sandbox).
- [ ] Build Deterministic X-Ray Profiler (`core/profiler.py` + `tests/test_profiler.py`).
- [ ] Finalize Lead Data Scientist Checklist & Evaluation Gates.
- [ ] Build **Squad 1: Data Cleaning Subgraph** (`agents/cleaning_squad.py` + `tests/test_cleaning_squad.py`).
- [ ] Build **Squad 2: EDA & Problem Framing Subgraph**.
- [ ] Build **Squad 3: Model Training & Optimization Subgraph**.
- [ ] Build **Squad 4: Storytelling & UI Layer (`app.py`)**.

---

## 🎯 Next Steps
1. Lock down the exact Data Cleaning Checklist & Reviewer Evaluation Gates.
2. Save theory note on **Automated Tabular Data Cleaning & Validation Gates** (`theory_concepts/data_cleaning_checklist.md`).
3. Implement `core/profiler.py` (Deterministic Data X-Ray) with companion unit tests (`tests/test_profiler.py`).
