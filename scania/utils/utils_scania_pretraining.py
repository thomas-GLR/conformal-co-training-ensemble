"""Scania side of the separate pretraining step (see ``shared.utils.utils_pretrained_models``).

* :func:`scania_dataset_fingerprint` - the dataset part of the pretraining fingerprint.
* :func:`build_regenerate_command` - the ``run_pretraining_scania.py`` command shown when a
  training run finds no matching pretrained models.
* :func:`pretrain_scania` - what ``run_pretraining_scania.py`` runs.
"""

import subprocess
from typing import Any

from enums import DatasetVersion
from scania.dataset import ScaniaDataModule
from scania.utils.utils_scania import override_dataset_params_from_cache_manifest
from shared.utils import necessary_shared_keys as shared_keys
from shared.utils.config import extract_dataset_params_from_config, extract_model_params_from_config
from shared.utils.seed import set_seed
from shared.utils.utils_cotraining_common import parse_models_config
from shared.utils.utils_pretrained_models import build_pretraining_fingerprint, generate_pretrained_models

# Dataset params a pretraining config must hold (the loader-only ones such as num_workers are
# optional and do not enter the fingerprint).
NECESSARY_PRETRAINING_DATASET_KEYS = [
    shared_keys.SEQUENCE_LEN,
    shared_keys.SEED,
    shared_keys.VALIDATION_RATE,
    shared_keys.BATCH_SIZE,
]


def scania_dataset_fingerprint(data_module: ScaniaDataModule) -> dict[str, Any]:
    """Split-defining dataset params of a set-up ``ScaniaDataModule``.

    ``_cache_config`` holds every param that changes the data content (with defaults filled in,
    and pinned to the cache under ``force_load_from_cache``); ``pad_mode`` changes the windows
    without touching the cache, so it is added. Loader-only params (num_workers, pin_memory,
    shuffle_loader, return_sequence_label) do not change the pretrained weights and are left out;
    ``batch_size`` is recorded at the top level of the fingerprint.

    Args:
        data_module: The data module, after ``setup()``.

    Returns:
        The dataset fingerprint.
    """
    return {**data_module._cache_config(), "pad_mode": data_module.pad_mode}


def scania_pretraining_fingerprint(
        data_module: ScaniaDataModule,
        models_cfg: list[dict],
        batch_size: int,
) -> dict[str, Any]:
    """Full pretraining fingerprint for a Scania run."""
    return build_pretraining_fingerprint(
        dataset_version=DatasetVersion.SCANIA,
        dataset_fingerprint=scania_dataset_fingerprint(data_module),
        models_cfg=models_cfg,
        batch_size=batch_size,
    )


def build_regenerate_command(
        pretraining_config: str,
        pretrained_dir: str,
        dataset_root: str,
        dataset_cache_dir: str | None,
        force_load_from_cache: bool,
) -> str:
    """The ``run_pretraining_scania.py`` command that generates ``pretrained_dir``."""
    args = [
        "python", "run_pretraining_scania.py",
        "--pretraining-config", pretraining_config,
        "--pretrained-model-dir", pretrained_dir,
        "--dataset-root", dataset_root,
    ]
    if dataset_cache_dir is not None:
        args += ["--dataset-cache-dir", dataset_cache_dir]
    if force_load_from_cache:
        args.append("--force-load-from-cache")
    return subprocess.list2cmdline(args)


def pretrain_scania(
        pretraining_config_path: str,
        pretrained_dir: str,
        dataset_root: str,
        dataset_cache_dir: str | None,
        force_load_from_cache: bool,
) -> None:
    """Generate the pretrained models of a Scania pretraining config into ``pretrained_dir``.

    Runs exactly the steps a conformal co-training ensemble training run takes before its
    pretraining (seeding, data loading, model creation), so the global torch RNG is in the same
    state and the weights match the ones an in-process pretraining produced.

    Args:
        pretraining_config_path: JSON with ``dataset_params`` and ``model_params.models`` (same
            layout as ``conformal_cotraining_ensemble.json``, without ``training_params``).
        pretrained_dir: Output folder (missing or empty, or already generated with the same
            parameters).
        dataset_root: Root directory of the Scania data files.
        dataset_cache_dir: Scania dataset cache directory.
        force_load_from_cache: Pin the dataset to the cache in ``dataset_cache_dir``.

    Raises:
        PretrainedManifestMismatchError: If ``pretrained_dir`` holds something else.
    """
    # Imported here: utils_conformal_cotraining_ensemble imports this module.
    from shared.utils.utils_conformal_cotraining_ensemble import _get_cotraining_ensemble_dataset_for_training

    dataset_params = extract_dataset_params_from_config(
        config_path=pretraining_config_path,
        necessary_keys=NECESSARY_PRETRAINING_DATASET_KEYS,
    )
    model_params = extract_model_params_from_config(
        pretraining_config_path,
        necessary_keys=[shared_keys.MODELS],
    )
    models_cfg = model_params[shared_keys.MODELS]

    if force_load_from_cache:
        dataset_params = override_dataset_params_from_cache_manifest(
            dataset_params=dataset_params,
            cache_dir=dataset_cache_dir,
            dataset_root=dataset_root,
        )
    dataset_params["cache_dir"] = dataset_cache_dir

    seed = dataset_params[shared_keys.SEED]
    sequence_len = dataset_params[shared_keys.SEQUENCE_LEN]
    batch_size = dataset_params[shared_keys.BATCH_SIZE]

    # Same order as the training entry points: seed, data, model creation, builder snapshot
    # (replayed inside generate_pretrained_models), pretraining.
    set_seed(seed)

    print("Creating data loader with the following parameters :")
    print(dataset_params)
    data = _get_cotraining_ensemble_dataset_for_training(
        dataset_version=DatasetVersion.SCANIA,
        dataset_params=dataset_params,
        dataset_root=dataset_root,
        force_load_from_cache=force_load_from_cache,
    )

    _, module_builders, meta = parse_models_config(
        models_cfg=models_cfg,
        feature_num=data.feature_num,
        sequence_len=sequence_len,
        targets_uncensored=data.targets_uncensored,
    )

    fingerprint = scania_pretraining_fingerprint(
        data_module=data.scania_data_module,
        models_cfg=models_cfg,
        batch_size=batch_size,
    )

    generate_pretrained_models(
        output_dir=pretrained_dir,
        fingerprint=fingerprint,
        module_builders=module_builders,
        version_strs=meta["version_strs"],
        max_epochs=meta["max_epochs"],
        patiences=meta["patiences"],
        batch_size=batch_size,
        failure_data=data.features_uncensored,
        failure_label=data.targets_uncensored,
        val_data=data.val_features,
        val_label=data.val_targets,
    )
