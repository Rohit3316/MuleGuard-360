from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "MuleGuard 360"
    environment: str = "development"
    log_level: str = "INFO"

    database_url: str = "postgresql://muleguard:password@localhost:5432/muleguard"

    model_path: str = "models/fraud_model.pkl"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()

