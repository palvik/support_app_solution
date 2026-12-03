"""Application configuration, read from environment variables and the shared .env file.

Configuration is anything that changes between environments without a code change:
the model name, the application name, a timeout. A secret is configuration that
must stay confidential, such as the API key.

`.env` is a local-development convenience, not a production secret store.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


def find_env_file() -> Path:
    """Locate the shared .env from this file's location, not the terminal's directory.

    The Module 8 package root contains a `.module8-root` marker file. A project
    copied somewhere else falls back to a .env in its own folder.
    """
    project = Path(__file__).resolve().parents[1]
    for folder in (project, *project.parents):
        if (folder / '.module8-root').is_file():
            return folder / '.env'
    return project / '.env'


class Settings(BaseSettings):
    """Typed configuration. An exported environment variable overrides the .env file."""

    model_config = SettingsConfigDict(
        env_file=find_env_file(), env_file_encoding='utf-8', extra='ignore'
    )

    app_name: str = 'Junior AI Engineer Support API'
    model_name: str = 'openai:gpt-5-mini'
    # A valid type is not enough: a timeout must also be a positive, finite number of seconds.
    model_timeout_seconds: float = Field(default=60.0, gt=0, allow_inf_nan=False)
    # The course recordings use low: same answers in fewer tokens. Empty = the model's own default.
    reasoning_effort: str | None = 'low'
    # Module 8: bounds for one request (see app/limits.py).
    max_model_calls: int = Field(default=6, gt=0)  # model calls per request, repairs included
    request_deadline_seconds: float = Field(default=120.0, gt=0, allow_inf_nan=False)
    # Module 8: the delay before a read-only tool's retry (Exercise 1, task 1).
    tool_retry_delay_seconds: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    # Module 8: how search_policy searches (app/tools.py make_search_policy).
    search_k: int = Field(default=3, ge=1, le=10)  # sections returned per search
    search_show_status: bool = False  # show each section's status and effective date to the model
    search_exclude_superseded: bool = False  # leave superseded documents out of the index
    search_stemming: bool = False  # match 'credits' with 'credit' (app/retrieval.py light_stem)
    # Module 8: which system prompt version the agent uses (app/agent.py PROMPTS).
    prompt_version: str = 'support-v2'
    # Module 8: run records (app/recording.py). One JSON line per request, in this folder.
    record_runs: bool = True
    runs_dir: Path = Path(__file__).resolve().parents[1] / 'runs'
    # A secret: SecretStr hides the value when the settings are printed or logged.
    openai_api_key: SecretStr | None = None


@lru_cache
def get_settings() -> Settings:
    """Read configuration once per process. Restart the server after editing .env."""
    return Settings()
