"""Settings from the environment and `.env`."""

from pathlib import Path

from pydantic import Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigError(Exception):
    """Configuration is missing or invalid. The message never contains values."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", ".env.local"), env_ignore_empty=True, extra="ignore")

    openai_api_key: SecretStr
    openai_base_url: str | None = None
    tavily_api_key: SecretStr
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    corpus_dir: Path = Path("corpus")
    chroma_dir: Path = Path("data/chroma")
    model_max_tokens: int = Field(default=8000, ge=1)  # reasoning included
    reasoning_effort: str | None = None  # only for reasoning models, e.g. low
    max_tool_calls: int = Field(default=5, ge=1)
    max_parallel_research: int = Field(default=4, ge=1)  # 1 for a single local model
    model_timeout_seconds: float = Field(default=120, gt=0)  # local models are slow

    @model_validator(mode="before")
    @classmethod
    def _drop_blank(cls, data: dict) -> dict:
        return {k: v for k, v in data.items() if not (isinstance(v, str) and not v.strip())}


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as exc:
        problems = [
            f"{'missing' if e['type'] == 'missing' else 'invalid'} {str(e['loc'][0]).upper()}"
            for e in exc.errors()
        ]
        # `from None`: the pydantic error echoes input values, which may be secrets.
        raise ConfigError(f"Configuration error: {', '.join(problems)}") from None
