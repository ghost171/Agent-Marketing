"""Configuration management for the AI Sales Assistant."""
import os
from typing import Literal
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings."""

    # API Keys
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    # Model Configuration
    primary_model: str = Field(default="", alias="PRIMARY_MODEL")
    fallback_model: str = Field(default="claude-3-sonnet-20240229", alias="FALLBACK_MODEL")

    # OpenAI-Compatible API Support (Together AI, Groq, LM Studio, etc.)
    openai_base_url: str = Field(default="", alias="OPENAI_BASE_URL")

    # Ollama Configuration
    use_ollama: bool = Field(default=False, alias="USE_OLLAMA")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="llama3.1", alias="OLLAMA_MODEL")

    # HuggingFace Configuration (FREE)
    use_huggingface: bool = Field(default=False, alias="USE_HUGGINGFACE")
    huggingface_api_key: str = Field(default="", alias="HUGGINGFACE_API_KEY")
    huggingface_model: str = Field(default="mistralai/Mistral-7B-Instruct-v0.2", alias="HUGGINGFACE_MODEL")

    # Application Settings
    debug: bool = Field(default=True, alias="DEBUG")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    host: str = Field(default="0.0.0.0", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    class Config:
        env_file = ".env"
        case_sensitive = False


# Global settings instance
settings = Settings()
