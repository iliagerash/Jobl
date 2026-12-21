from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class SyncSettings(BaseSettings):
    log_level: str = "INFO"
    # The Parser's export API (its /export/v1/all/jobs route, with jobl-sync's own token); the
    # certificate is the Parser's own CA's, as the boards use it.
    parser_export_url: str = Field(default="https://139.162.187.215:8443", alias="PARSER_EXPORT_URL")
    parser_export_token: str = Field(alias="PARSER_EXPORT_TOKEN")
    parser_ca_file: str = Field(default=str(Path(__file__).with_name("parser-ca.pem")), alias="PARSER_CA_FILE")
    database_url: str = Field(alias="DATABASE_URL")
    export_destination: str = Field(default="jobl.ai", alias="EXPORT_DESTINATION")
    sync_batch_size: int = Field(default=1000, alias="SYNC_BATCH_SIZE")

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


settings = SyncSettings()
