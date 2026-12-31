from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "Jobl API"
    app_version: str = "0.1.0"
    api_prefix: str = "/v1"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/jobl"

    # Folder with one categorizer per language (optional, category field is null if absent)
    categorizer_model_path: str | None = None

    # Bi-encoder (ONNX — optional, embedding field is null if absent)
    biencoder_model_path: str | None = None

    # Job titles from the reviewed list (needs the bi-encoder)
    job_titles_path: str = "models/job_titles.pkl"

    # Folder with one pay model per country (optional, salary_prediction is null if absent)
    salary_model_path: str | None = None

    # Labelling UI
    verified_labelling: bool = False

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @field_validator(
        "categorizer_model_path", "biencoder_model_path",
        "job_titles_path", "salary_model_path", mode="after",
    )
    @classmethod
    def _resolve_path(cls, v: str | None) -> str | None:
        if not v:
            return None
        p = Path(v)
        return str(p if p.is_absolute() else _PROJECT_ROOT / p)


settings = Settings()
