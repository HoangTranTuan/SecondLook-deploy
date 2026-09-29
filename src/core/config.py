from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetConfig(ConfigModel):
    name: str
    clean_split_dir: Path
    split: Literal["train", "val"]
    class_names: dict[int, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_unique_class_names(self) -> "DatasetConfig":
        if len(set(self.class_names.values())) != len(self.class_names):
            raise ValueError("dataset.class_names phải có tên class duy nhất")
        return self

    @property
    def split_dir(self) -> Path:
        base_dir = self.clean_split_dir
        if not base_dir.is_absolute():
            base_dir = PROJECT_ROOT / base_dir
        return base_dir / self.split

    @property
    def images_dir(self) -> Path:
        return self.split_dir / "images"

    @property
    def labels_dir(self) -> Path:
        return self.split_dir / "labels"


class NoiseLevels(ConfigModel):
    light: int = Field(gt=0)
    medium: int = Field(gt=0)
    heavy: int = Field(gt=0)


class InjectorSettings(ConfigModel):
    global_seed: int

    injection_ratio: float = Field(
        gt=0.0,
        le=1.0,
    )
    noise_level: Literal[
        "light",
        "medium",
        "heavy",
    ]

    noise_levels: NoiseLevels

    class_confusion: dict[
        str,
        list[str],
    ]

    output_dir: Path

    @property
    def active_noise_pixels(self) -> int:
        return getattr(self.noise_levels, self.noise_level)


class ModelVersions(ConfigModel):
    reference_detector: str
    injector: str


class AppConfig(ConfigModel):
    dataset: DatasetConfig
    injector_settings: InjectorSettings
    model_versions: ModelVersions


def load_config(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> AppConfig:
    """
    Đọc configs/config.yaml và validate bằng Pydantic.
    """

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Không tìm thấy config file: {config_path}")

    with config_path.open(
        encoding="utf-8",
    ) as f:
        raw_config = yaml.safe_load(f)

    if not isinstance(raw_config, dict):
        raise ValueError("config.yaml không chứa YAML object hợp lệ")

    return AppConfig.model_validate(raw_config)


if __name__ == "__main__":
    config = load_config()

    print("=== CONFIG CHECK ===")

    print(f"Dataset          : {config.dataset.name}")

    print(f"Clean split      : {config.dataset.clean_split_dir}")

    print(f"Injector split   : {config.dataset.split}")

    print(f"Split images     : {config.dataset.images_dir}")

    print(f"Global seed      : {config.injector_settings.global_seed}")

    print(f"Injection ratio  : {config.injector_settings.injection_ratio}")

    print(f"Noise levels     : {config.injector_settings.noise_levels.model_dump()}")

    print(f"Injector version : {config.model_versions.injector}")

    print("\nPASS: config.yaml hợp lệ.")
