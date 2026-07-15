from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="YSD_", env_file=".env")

    camera_index: int = 0
    weights: str = "yolo11n.pt"
    confidence: float = 0.4
    device: str = "auto"  # "auto" | "cpu" | "mps" | "cuda"
    jpeg_quality: int = 80
    host: str = "0.0.0.0"
    port: int = 8000


settings = Settings()
