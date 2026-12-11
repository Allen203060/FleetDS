# LangGraph Subgraph Orchestration & Streaming

## Key Concepts
1. **Compiled Subgraphs as Parent Nodes:**
   - In LangGraph, a compiled `StateGraph` (`build_cleaning_squad_graph()`) is itself a `Runnable` that can be registered directly as a node inside a parent `StateGraph` (`workflow.add_node("cleaning_squad", build_cleaning_squad_graph())`).
   - Shared state keys (`messages`, `last_approved_path`, `candidate_path`, `checklist`, `step_attempts`, `approved_scripts`) flow automatically between the parent (`SupervisedCleaningState`) and the child subgraph (`CleaningSquadState`).
2. **Hierarchical Pipeline Topology (`core/graph.py`):**
   - **Root Graph:** `START -> intake (_intake_node) -> split (_split_node) -> route_after_split -> cleaning_squad -> finalize -> END`.
   - **Cleaning Squad Subgraph:** `reviewer_plan <-> coder <-> sandbox (CodeExecutor + DataProfiler) <-> reviewer_eval`.
3. **Subgraph Streaming (`subgraphs=True`):**
   - `graph.stream(initial_state, stream_mode="updates", subgraphs=True)` yields `(namespace, chunk)` tuples.
   - `namespace == ()` identifies root nodes (`intake`, `split`, `finalize`, and the final `cleaning_squad` rollup); `namespace != ()` identifies inner subgraph nodes (`reviewer_plan`, `coder`, `sandbox`, `reviewer_eval`).
   - Skipping `messages` on the parent-level `"cleaning_squad"` rollup prevents printing subgraph messages twice.
