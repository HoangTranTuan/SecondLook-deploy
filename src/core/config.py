from pathlib import Path

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


class DatasetConfig(BaseModel):
    name: str
    clean_split_dir: str
    split: str
    image_shape: tuple[int, int]
    class_names: dict[int, str] = {}

    @property
    def train_images(self) -> str:
        return str(
            PROJECT_ROOT
            / self.clean_split_dir
            / "train"
            / "images"
        )

    @property
    def train_labels(self) -> str:
        return str(
            PROJECT_ROOT
            / self.clean_split_dir
            / "train"
            / "labels"
        )

    @property
    def val_images(self) -> str:
        return str(
            PROJECT_ROOT
            / self.clean_split_dir
            / "val"
            / "images"
        )

    @property
    def val_labels(self) -> str:
        return str(
            PROJECT_ROOT
            / self.clean_split_dir
            / "val"
            / "labels"
        )


class NoiseLevels(BaseModel):
    light: int = Field(gt=0)
    medium: int = Field(gt=0)
    heavy: int = Field(gt=0)


class InjectorSettings(BaseModel):
    global_seed: int

    injection_ratio: float = Field(
        gt=0.0,
        le=1.0,
    )

    noise_levels: NoiseLevels

    class_confusion: dict[
        str,
        list[str],
    ]

    output_dir: str
    images_dir: str


class ModelVersions(BaseModel):
    reference_detector: str
    injector: str


class AppConfig(BaseModel):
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
        raise FileNotFoundError(
            f"Không tìm thấy config file: {config_path}"
        )

    with config_path.open(
        encoding="utf-8",
    ) as f:
        raw_config = yaml.safe_load(f)

    if not isinstance(raw_config, dict):
        raise ValueError(
            "config.yaml không chứa YAML object hợp lệ"
        )

    return AppConfig.model_validate(raw_config)


if __name__ == "__main__":
    config = load_config()

    print("=== CONFIG CHECK ===")

    print(
        f"Dataset          : "
        f"{config.dataset.name}"
    )

    print(
        f"Clean split      : "
        f"{config.dataset.clean_split_dir}"
    )

    print(
        f"Injector split   : "
        f"{config.dataset.split}"
    )

    print(
        f"Train images     : "
        f"{config.dataset.train_images}"
    )

    print(
        f"Global seed      : "
        f"{config.injector_settings.global_seed}"
    )

    print(
        f"Injection ratio  : "
        f"{config.injector_settings.injection_ratio}"
    )

    print(
        "Noise levels     : "
        f"{config.injector_settings.noise_levels.model_dump()}"
    )

    print(
        f"Injector version : "
        f"{config.model_versions.injector}"
    )

    print(
        "\nPASS: config.yaml hợp lệ."
    )
