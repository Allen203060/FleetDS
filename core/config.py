import os
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()


class AppConfig:
    """Central configuration for models, keys, GCP Vertex AI, and paths."""
    USE_VERTEXAI: bool = os.getenv("GOOGLE_GENAI_USE_VERTEXAI", "false").lower() == "true"
    GCP_PROJECT_ID: str = os.getenv("GOOGLE_CLOUD_PROJECT", "")
    GCP_LOCATION: str = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", os.getenv("GEMINI_API_KEY", ""))
    DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "gemini-3.5-flash-lite")
    DATA_DIR: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))

    @classmethod
    def validate(cls):
        if cls.USE_VERTEXAI:
            if not cls.GCP_PROJECT_ID:
                raise ValueError("Missing GOOGLE_CLOUD_PROJECT in environment or .env file for Vertex AI.")
        elif not cls.GOOGLE_API_KEY:
            raise ValueError("Missing GOOGLE_API_KEY or GEMINI_API_KEY in environment or .env file.")