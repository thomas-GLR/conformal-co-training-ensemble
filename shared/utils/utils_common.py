import json
import os

import torch
from lightning import LightningModule
from torch import nn
from torchmetrics.functional import mean_squared_error

from lightning_module import BasicLightningModule
from models import CNN1D, Simple_LSTM, TransformerFeatures
from enums import ModelVersion, DatasetVersion

from scania.utils.metrics import scania_score

RUN_PARAMETERS = "run_parameters.json"


def assert_data_is_valid(
        checkpoints_path: str,
        results_path: str,
        dataset_root: str,
):
    """
    Check if all paths exists

    Args:
        checkpoints_path: the path of the checkpoints
        results_path: the path of the results
        dataset_root: the path of the dataset

    """
    assert os.path.exists(checkpoints_path), f"{checkpoints_path} does not exist"
    assert os.path.exists(results_path), f"{results_path} does not exist"
    assert os.path.exists(dataset_root), f"{dataset_root} does not exist"


def save_train_parameters(
        results_path: str,
        dataset_parameters: dict,
        training_parameters: dict,
        model_parameters: dict,
) -> None:
    """Save dataset, training, and model parameters into a JSON file.

    Args:
        results_path: Directory where run_parameters.json will be saved.
        dataset_parameters: Dictionary of dataset parameters.
        training_parameters: Dictionary of training parameters.
        model_parameters: Dictionary of model parameters.
    """
    run_parameters = {
        "dataset_parameters": dataset_parameters,
        "training_parameters": training_parameters,
        "model_parameters": model_parameters,
    }

    with open(os.path.join(results_path, RUN_PARAMETERS), "w") as f:
        json.dump(run_parameters, f, indent=2)
    print(f"Parameters written to {results_path}")


def create_and_get_checkpoints_results_path(
    model_version: ModelVersion,
    dataset_version: DatasetVersion,
    datetime_for_folders: str,
    checkpoints_path: str,
    results_path: str,
) -> tuple[str, str]:
    match dataset_version:
        case DatasetVersion.SCANIA:
            folder_for_current_training = f"model-{model_version.value}-scania-{datetime_for_folders}"
        case _:
            raise ValueError(f"{dataset_version} is not a valid dataset version")

    final_checkpoints_path = os.path.join(checkpoints_path, folder_for_current_training)
    os.makedirs(final_checkpoints_path, exist_ok=True)

    final_results_path = os.path.join(results_path, folder_for_current_training)
    os.makedirs(final_results_path, exist_ok=True)

    return final_checkpoints_path, final_results_path


def creating_model(
        model_params: dict,
        model_version: ModelVersion,
        num_features: int,
        sequence_len: int,
) -> nn.Module:
    """
    Instantiate a neural network model.

    Args:
        model_params: Architecture parameter dictionary.
        model_version: ModelVersion enum.
        num_features: Number of input sensor features.
        sequence_len: Input sequence length.

    Returns:
        A nn.Module instance.

    """
    match model_version:
        case ModelVersion.CNN:
            return CNN1D(num_features=num_features)
        case ModelVersion.LSTM:
            model_params.update({
                "feature_num": num_features,
                "sequence_len": sequence_len,
            })
            return Simple_LSTM(**model_params)
        case ModelVersion.TRANSFORMER_FEATURES:
            model_params.update({
                "feature_num": num_features,
                "sequence_len": sequence_len,
            })
            return TransformerFeatures(**model_params)
        case _:
            raise ValueError(f"{model_version.value} is not a valid backbone model version")


def build_scania_module(
    model_params: dict,
    model_version_value: str,
    feature_num: int,
    sequence_len: int,
    lr: float,
    weight_decay: float,
    target_mean: float,
    target_std: float,
) -> LightningModule:
    """
    Build a fresh ``BasicLightningModule`` wrapping a fresh Scania model.

    Meant to be wrapped in ``functools.partial`` and used as a module builder. It rebuilds the underlying ``nn.Module`` from its config via
    :func:`_creating_model` and wraps it in :class:`BasicLightningModule`.

    Args:
        model_params: The model's constructor params (inner config dict). Copied before
        use because :func:`_creating_model` mutates it via ``.update``.
        model_version_value: The model version string (e.g. ``"cnn"``), converted back to
        a :class:`ModelVersion`.
        feature_num: Number of input features.
        sequence_len: Input sequence length.
        lr: Learning rate for the wrapping module.
        weight_decay: the weight decay for the wrapping module.
        target_mean: RUL target mean for standardization (0.0 disables it).
        target_std: RUL target std for standardization (1.0 disables it).

    Returns:
        A fresh ``BasicLightningModule`` ready to train.
    """
    model = creating_model(dict(model_params), ModelVersion(model_version_value), feature_num, sequence_len)

    return BasicLightningModule(
        lr=lr,
        weight_decay=weight_decay,
        model=model,
        target_mean=target_mean,
        target_std=target_std,
    )

def criteria_rmse_callback(
        preds: torch.Tensor,
        targets: torch.Tensor
) -> float:
    rmse = mean_squared_error(preds, targets, squared=False)

    return rmse.item()


def criteria_score_callback(
        dataset_version: DatasetVersion,
        preds: torch.Tensor,
        targets: torch.Tensor
) -> float:
    """
    Function cost for a prediction/target tensor pair depending on the dataset version (SCANIA).

    Args:
        dataset_version: the version of the dataset (selects the cost function)
        preds: predicted RUL, shape (N,).
        targets: True RUL, shape (N,).

    Returns:
        The function cost as a Python float.
    """
    np_predictions = preds.detach().cpu().numpy().flatten()
    np_targets = targets.detach().cpu().numpy().flatten()

    match dataset_version:
        case DatasetVersion.SCANIA:
            return scania_score(
                np_predictions,
                np_targets,
            )
        case _:
            raise ValueError(f"{dataset_version} is not a valid dataset version")
