"""Settings, read from environment variables and a local ``.env`` file."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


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
    gateway_url: str | None = Field(
        default=None, description="A server that speaks the OpenAI API, such as http://host/v1."
    )
    gateway_key: SecretStr | None = None
    gateway_models: Annotated[list[str], NoDecode] = Field(
        default=[], description="Models to use there, best first. The rest are fallbacks."
    )
    max_parallel: int = Field(default=4, ge=1, description="Sections written at the same time.")
    home: Path = Field(
        default_factory=lambda: Path.home() / ".blog-agent", description="Where runs are kept."
    )

    public: bool = Field(
        default=False, description="Serve strangers: private posts, limits and a line."
    )
    public_posts: int = Field(default=3, description="Free posts a day for one visitor.")
    public_posts_per_address: int = Field(default=6, description="The same, for one network.")
    public_posts_total: int = Field(default=20, description="The same, for everyone together.")
    public_running: int = Field(default=2, ge=1, description="Runs that work at the same time.")
    public_keep_days: int = Field(default=7, ge=1, description="Days until a post is deleted.")

    @field_validator("gateway_models", mode="before")
    @classmethod
    def _split(cls, value: Any) -> Any:
        if isinstance(value, str):
            return [name.strip() for name in value.split(",") if name.strip()]
        return value
