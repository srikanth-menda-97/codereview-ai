from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Optional


class Settings(BaseSettings):
    # GitHub
    github_token: str = Field(..., description="GitHub personal access token")

    # LLM Provider
    llm_provider: str = Field(
        default="gemini", description="LLM provider: 'gemini' or 'openai'"
    )
    google_api_key: Optional[str] = Field(
        default=None, description="Google Gemini API key"
    )
    openai_api_key: Optional[str] = Field(
        default=None, description="OpenAI API key (optional)"
    )

    # Model settings
    model_name: str = Field(
        default="gemini-2.0-flash", description="Model name to use"
    )
    temperature: float = Field(default=0.1, description="LLM temperature")
    max_tokens: int = Field(default=4096, description="Max output tokens")

    # RAG settings
    faiss_index_path: str = Field(
        default="./data/faiss_index", description="Path to FAISS index"
    )
    chunk_size: int = Field(default=1000, description="RAG chunk size")
    chunk_overlap: int = Field(default=200, description="RAG chunk overlap")
    top_k: int = Field(default=5, description="Number of RAG results to retrieve")

    # MLflow
    mlflow_tracking_uri: str = Field(
        default="./mlruns", description="MLflow tracking URI"
    )
    mlflow_experiment_name: str = Field(
        default="codereview-ai", description="MLflow experiment name"
    )

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


def get_settings() -> Settings:
    return Settings()