# Supervised learning requests and shared state

A training request contains the dataset location, required target column, and optional user instructions.

Pydantic checks request values at runtime. Required string fields should reject missing, null, empty, and whitespace-only values. Preserve accepted column names exactly so they can match CSV headers.

LangGraph state holds information passed between workflow steps. A TypedDict describes the expected keys for type checking. Runtime input validation requires explicit checks or a validation model.

Each run needs fresh mutable lists and dictionaries so its messages and results cannot leak into another run.

The existing messages reducer, add_messages, merges incoming messages and updates messages with matching IDs. Ordinary state fields use replacement unless a reducer is supplied.

A valid request does not establish dataset suitability. Intake still needs to read the CSV, check the target, examine available labels, and resolve the prediction task before training.

Status on 2026-11-23: request and state implementation was supplied in chat for manual application. Execution and tests are pending.

Sources

- [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [Pydantic validators](https://docs.pydantic.dev/latest/concepts/validators/)
