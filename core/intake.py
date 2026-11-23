from typing import Optional
from pydantic import BaseModel, ConfigDict, field_validator
from core.state import SupervisedState


class TrainingRequest(BaseModel):
    """Validate the information supplied for a training run."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    raw_data_path: str
    target_column: str
    user_instructions: Optional[str] = None

    @field_validator("raw_data_path", "target_column")
    @classmethod
    def reject_blank_values(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A non-blank value is required.")

        return value


def create_initial_state(
    raw_data_path: str,
    target_column: str,
    user_instructions: Optional[str] = None,
) -> SupervisedState:
    """Validate a request and create fresh state for its run."""

    request = TrainingRequest(
        raw_data_path=raw_data_path,
        target_column=target_column,
        user_instructions=user_instructions,
    )

    return {
        "messages": [],
        "raw_data_path": request.raw_data_path,
        "cleaned_data_path": None,
        "target_column": request.target_column,
        "task_type": None,
        "current_agent": None,
        "generated_code": None,
        "execution_output": None,
        "execution_error": None,
        "metrics": {},
        "visualizations": [],
        "final_report": None,
        "user_instructions": request.user_instructions or "",
        "current_stage": "intake",
        "run_status": "pending",
    }