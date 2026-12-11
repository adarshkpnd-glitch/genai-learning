from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):

    GROQ_API_KEY: str
    GROQ_MODEL: str = "openai/gpt-oss-20b"

    DATABASE_URL: str = "sqlite:///./research.db"

    MAX_SUBQUESTIONS: int = 4
    MAX_PAGES: int = 8
    MAX_REVISION_CYCLES: int = 2

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()