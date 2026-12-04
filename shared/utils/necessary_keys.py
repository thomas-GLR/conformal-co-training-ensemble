from types import ModuleType

from shared.utils import necessary_shared_keys
from enums import ModelVersion


def get_necessary_dataset_keys(model_version: ModelVersion, necessary_keys_module: ModuleType) -> list[str]:
    match model_version:
        case ModelVersion.CONFORMAL_COTRAINING_ENSEMBLE:
            return necessary_keys_module.CONFORMAL_CO_TRAINING_ENSEMBLE_NECESSARY_DATASET_KEYS
        case _:
            raise ValueError(f"Model version {model_version.value} not supported")


def get_necessary_model_keys(model_version: ModelVersion) -> list[str]:
    match model_version:
        case ModelVersion.CONFORMAL_COTRAINING_ENSEMBLE:
            return necessary_shared_keys.NECESSARY_CONFORMAL_CO_TRAINING_ENSEMBLE_KEYS
        case _:
            raise ValueError(f"Model version {model_version.value} not supported")


def get_necessary_training_keys(model_version: ModelVersion) -> list[str]:
    match model_version:
        case ModelVersion.CONFORMAL_COTRAINING_ENSEMBLE:
            return necessary_shared_keys.NECESSARY_TRAINING_CONFORMAL_CO_TRAINING_ENSEMBLE_KEYS
        case _:
            raise ValueError(f"Model version {model_version.value} not supported")
