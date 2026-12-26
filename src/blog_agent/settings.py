"""Settings, read from environment variables and a local ``.env`` file."""

from __future__ import annotations

from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="BLOG_AGENT_", env_ignore_empty=True, extra="ignore"
    )

    groq_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GROQ_API_KEY")
    )
    tavily_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("TAVILY_API_KEY")
    )

    groq_url: str = "https://api.groq.com"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_context: int = Field(
        default=8192, description="Tokens a local model may read and write."
    )
    max_parallel: int = Field(default=4, ge=1, description="Sections written at the same time.")
    home: Path = Field(
        default_factory=lambda: Path.home() / ".blog-agent", description="Where runs are kept."
    )
