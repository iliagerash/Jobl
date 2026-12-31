from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    app_name: str = "Jobl API"
    app_version: str = "0.1.0"
    api_prefix: str = "/v1"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/jobl"

    # Categorizer (LightGBM — optional, category field is null if absent)
    categorizer_model_path: str | None = None

    # Bi-encoder (ONNX — optional, embedding field is null if absent)
    biencoder_model_path: str | None = None

    # Pay prediction models directory (optional, salary_prediction is null if absent)
    intelligence_models_path: str | None = None

    # New models (DEV_PLAN.md D14). Without these settings the ones above decide.
    categorizer_model_dir: str | None = None  # one categorizer per language
    job_titles: bool = False  # titles from the job_titles list, by job_titles_path
    job_titles_path: str = "models/job_titles.pkl"
    salary_models_dir: str | None = None  # one pay model per country

    # Labelling UI
    verified_labelling: bool = False

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @field_validator(
        "categorizer_model_path", "biencoder_model_path", "intelligence_models_path",
        "categorizer_model_dir", "job_titles_path", "salary_models_dir", mode="after",
    )
    @classmethod
    def _resolve_path(cls, v: str | None) -> str | None:
        if not v:
            return None
        p = Path(v)
        return str(p if p.is_absolute() else _PROJECT_ROOT / p)


settings = Settings()
