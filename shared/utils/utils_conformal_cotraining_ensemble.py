import os
from datetime import datetime
from typing import Any

from shared.utils.ConformalCoTrainingEnsembleData import ConformalCoTrainingEnsembleData
from shared.utils.utils_cotraining_common import parse_models_config, save_ensemble_checkpoints
from shared.utils import necessary_shared_keys as shared_keys
from enums import ModelVersion, DatasetVersion
from models.ConformalCoTrainingEnsemble import ConformalCoTrainingEnsemble
from scania.dataset import ScaniaDataModule
from shared.utils.seed import set_seed
from shared.utils.utils_common import (
    assert_data_is_valid,
    create_and_get_checkpoints_results_path,
    save_train_parameters,
    criteria_score_callback,
    criteria_rmse_callback,
)
from shared.utils.utils_pretrained_models import load_pretrained_models
from scania.utils.utils_scania_pretraining import scania_pretraining_fingerprint


def train_model(
    checkpoints_path: str,
    results_path: str,
    model_version: ModelVersion,
    dataset_version: DatasetVersion,
    # Dataset params
    dataset_params: dict[str, Any],
    dataset_root: str,
    # Model params
    models_params: list[dict],
    # Training params
    training_params: dict[str, Any],
    force_load_from_cache: bool,
    pretrained_model_dir: str | None,
    pretraining_regenerate_command: str | None = None,
    datetime_for_folders: str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S"),
) -> None:
    seed = dataset_params[shared_keys.SEED]

    models_params = models_params[shared_keys.MODELS]

    set_seed(seed)

    training_kwargs = training_params.copy()

    sequence_len = dataset_params[shared_keys.SEQUENCE_LEN]
    batch_size = dataset_params[shared_keys.BATCH_SIZE]

    # Training params for conformal co-training ensemble
    iterations = training_params.pop(shared_keys.ITERATIONS)
    suspension_pool_size = training_params.pop(shared_keys.SUSPENSION_POOL_SIZE)
    add_ratio = training_params.pop(shared_keys.ADD_RATIO)

    assert_data_is_valid(
        checkpoints_path=checkpoints_path,
        results_path=results_path,
        dataset_root=dataset_root,
    )

    final_checkpoints_path, final_results_path = create_and_get_checkpoints_results_path(
        model_version=model_version,
        dataset_version=dataset_version,
        datetime_for_folders=datetime_for_folders,
        checkpoints_path=checkpoints_path,
        results_path=results_path,
    )

    if shared_keys.VALIDATION_RATE not in dataset_params and dataset_params[shared_keys.VALIDATION_RATE] <= 0:
        raise ValueError(
            "The co-training ensemble needs a validation set for early stopping / best-model "
            "selection, conformal calibration and the ensemble weights. Set validation_rate > 0."
        )

    print("Creating data loader with the following parameters :")
    print(dataset_params)

    conformal_cotraining_ensemble_data: ConformalCoTrainingEnsembleData = _get_cotraining_ensemble_dataset_for_training(
        dataset_version=dataset_version,
        dataset_params=dataset_params,
        dataset_root=dataset_root,
        force_load_from_cache=force_load_from_cache,
    )

    nn_modules, module_builders, meta = parse_models_config(
        models_cfg=models_params,
        feature_num=conformal_cotraining_ensemble_data.feature_num,
        sequence_len=sequence_len,
        targets_uncensored=conformal_cotraining_ensemble_data.targets_uncensored,
    )
    number_of_models = len(nn_modules)

    training_kwargs["lr"]=meta["lr"]
    training_kwargs["weight_decay"]=meta["weight_decay"]
    training_kwargs["max_epochs"]=meta["max_epochs"]
    training_kwargs["patiences"]=meta["patiences"]

    save_train_parameters(
        results_path=final_results_path,
        dataset_parameters=dataset_params,
        training_parameters=training_kwargs,
        model_parameters={"models": models_params},
    )

    print(f"Creating conformal co-training ensemble with {number_of_models} models: {meta['version_strs']}")

    ensemble = ConformalCoTrainingEnsemble(
        models=nn_modules,
        verbose=1,
        dataset_version=dataset_version,
        **training_params
    )

    ensemble.setup_training_builder(
        module_builders=module_builders,
        max_epochs=meta["max_epochs"],
        patiences=meta["patiences"],
        batchs_size=[batch_size] * number_of_models,
        shuffle_dataloaders=[True] * number_of_models,
    )

    print("Training conformal co-training ensemble...")

    # Persistent run log next to the results. Created (truncated) here with a metadata
    # header, then handed to the ensemble which appends every log message under it
    # regardless of verbose.
    log_file_path = os.path.join(final_results_path, "log.txt")
    with open(log_file_path, "w", encoding="utf-8") as f:
        f.write("=== Conformal co-training ensemble run ===\n")
        f.write(f"Datetime: {datetime_for_folders}\n")
        f.write(f"Model version: {model_version.value}\n")
        f.write(f"Models ({number_of_models}): {meta['version_strs']}\n")
        f.write("=====================================\n")

    pretrained_models = None

    if pretrained_model_dir is not None:
        # Pretrained models are generated beforehand by run_pretraining_<dataset>.py; a training
        # run only loads them, after checking they were generated with its own parameters.
        if dataset_version != DatasetVersion.SCANIA:
            raise NotImplementedError(
                f"Pretrained models are not implemented yet for {dataset_version.value}.")
        print("Loading pre-trained model...")
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(f"Loading pre-trained models from {pretrained_model_dir}...\n")

        pretrained_models = load_pretrained_models(
            pretrained_dir=pretrained_model_dir,
            expected_fingerprint=scania_pretraining_fingerprint(
                data_module=conformal_cotraining_ensemble_data.scania_data_module,
                models_cfg=models_params,
                batch_size=batch_size,
            ),
            regenerate_command=pretraining_regenerate_command or "python run_pretraining_scania.py ...",
            # The ensemble may use only some of the folder's models (e.g. 2 of 3): only those are
            # matched and loaded.
            allow_model_subset=True,
        )

    metrics_file = f"{final_results_path}/{model_version.value}-per-stage-scania.csv"

    ensemble.train(
        iterations=iterations,
        suspension_pool_size=suspension_pool_size,
        add_ratio=add_ratio,
        failure_data=conformal_cotraining_ensemble_data.features_uncensored,
        failure_label=conformal_cotraining_ensemble_data.targets_uncensored,
        suspension_data=conformal_cotraining_ensemble_data.features_censored,
        suspension_ids=conformal_cotraining_ensemble_data.ids_censored,
        val_data=conformal_cotraining_ensemble_data.val_features,
        val_label=conformal_cotraining_ensemble_data.val_targets,
        calib_data=conformal_cotraining_ensemble_data.calib_features,
        calib_label=conformal_cotraining_ensemble_data.calib_targets,
        suspension_lower_bounds=conformal_cotraining_ensemble_data.censored_lower_bounds,
        suspension_time_steps=conformal_cotraining_ensemble_data.censored_time_steps,
        test_data=conformal_cotraining_ensemble_data.test_features,
        test_label=conformal_cotraining_ensemble_data.test_targets,
        score_callback=criteria_score_callback,
        weight_callback=criteria_rmse_callback,
        weight_mode="min",
        metrics_file=metrics_file,
        log_file=log_file_path,
        pool_seed=seed,
        pretrained_models=pretrained_models,
    )

    ensemble.calculate_weights(
        x_test=conformal_cotraining_ensemble_data.val_features,
        target=conformal_cotraining_ensemble_data.val_targets,
        criteria_callback=criteria_rmse_callback,
        mode="min",
    )

    save_ensemble_checkpoints(
        ensemble=ensemble,
        model_version=model_version,
        checkpoints_path=final_checkpoints_path,
        version_strs=meta["version_strs"],
        model_specs=meta["model_specs"],
    )


def _get_cotraining_ensemble_dataset_for_training(
    dataset_version: DatasetVersion,
    dataset_params: dict[str, Any],
    dataset_root: str,
    force_load_from_cache: bool,
) -> ConformalCoTrainingEnsembleData:
    """
    Get the ConformalCoTrainingEnsembleData data for ConformalCoTrainingEnsemble depending on the dataset version.
    Only Scania is implemented for the moment.

    Args:
        dataset_version:the dataset version (SCANIA)
        dataset_params: the params to get datasets
        dataset_root: the root where the files of the dataset are stored

    Returns:
        All information for ConformalCoTrainingEnsemble stored inside ConformalCoTrainingEnsembleData
    """
    match dataset_version:
        case DatasetVersion.SCANIA:
            scania_data_module = ScaniaDataModule(
                data_dir=dataset_root,
                force_load_from_cache=force_load_from_cache,
                **dataset_params,
            )
            scania_data_module.setup()

            feature_num = len(scania_data_module.feature_cols)

            features_uncensored, targets_uncensored, features_censored, ids_censored = \
                scania_data_module.get_cotraining_tensors("train")
            # Per-window survival lower bounds for the censored data (row-aligned with the censored
            # features/ids above): clip the monotone-projected pseudo-labels up to the observed
            # time-to-study-end, feed the survival loss and filter physically invalid pseudo-labels.
            _, _, censored_lower_bounds = scania_data_module.get_censored_lower_bounds("train")
            # Per-window operational time steps for the censored data (row-aligned with the censored
            # features/ids above), used by the Delta-t-weighted isotonic projection.
            _, _, censored_time_steps = scania_data_module.get_censored_time_steps("train")
            # Labelled (uncensored) validation data: early stopping / best-checkpoint selection and
            # the ensemble weights (instead of the test set). Also the fallback conformal calibration
            # set when calib_rate == 0 (no dedicated calib split configured).
            val_features, val_targets, _, _ = scania_data_module.get_cotraining_tensors("val")
            test_features, test_targets, _, _ = scania_data_module.get_cotraining_tensors("test")
            # Dedicated calibration split (decoupled from the early-stopping val set) — only fetched
            # when calib_rate > 0; ensemble.train() falls back to val_data/val_label otherwise.
            calib_features, calib_targets = None, None
            if scania_data_module.calib_rate > 0:
                calib_features, calib_targets, _, _ = scania_data_module.get_cotraining_tensors("calib")

            return ConformalCoTrainingEnsembleData(
                feature_num=feature_num,
                features_uncensored=features_uncensored,
                targets_uncensored=targets_uncensored,
                features_censored=features_censored,
                ids_censored=ids_censored,
                test_features=test_features,
                test_targets=test_targets,
                val_features=val_features,
                val_targets=val_targets,
                scania_data_module=scania_data_module,
                censored_lower_bounds=censored_lower_bounds,
                censored_time_steps=censored_time_steps,
                calib_features=calib_features,
                calib_targets=calib_targets,
            )
        case _:
            raise ValueError(f"{dataset_version} is not a valid dataset version")