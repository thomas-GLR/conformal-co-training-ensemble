"""Generate and load the shared initial (pretrained) models of the co-training methods.

Pretraining is a separate step: a ``run_pretraining_<dataset>.py`` entry point calls
:func:`generate_pretrained_models`, and training runs only ever call
:func:`load_pretrained_models`, which never trains. Each pretrained folder holds a manifest with
the full **fingerprint** of the parameters that define the pretrained weights (dataset split
params, batch size, every model's architecture / optimiser / epochs / patience / target
standardization). Any disagreement raises an exception, both when generating into a non-empty
folder and when loading.

This module is dataset-agnostic: it takes tensors, module builders and a fingerprint. The
dataset-specific parts (building the data, the dataset part of the fingerprint, the command to
regenerate) live in adapters such as ``scania.utils.utils_scania_pretraining``.

Reproducibility: :func:`generate_pretrained_models` replays the global-torch-RNG draws of the
former in-process path (``setup_training_builder`` snapshot, then for each model "build every
model, then train one"), so, run after the same seeding / data loading / model creation, it
produces the same weights as a training run that used to pretrain in-process.
"""

import json
import os
from typing import Any, Callable

import torch
from lightning import LightningModule

from enums import DatasetVersion
from shared.utils.utils_training import TrainingSpec, train_module_from_spec

PRETRAINING_MANIFEST = "manifest.json"
MANIFEST_FORMAT_VERSION = 2

# Per-model fields of the fingerprint (besides the architecture name).
_MODEL_FINGERPRINT_FIELDS = (
    "model_params",
    "lr",
    "weight_decay",
    "max_epochs",
    "patience",
    "rul_target_standardization",
)


class PretrainedModelsNotFoundError(RuntimeError):
    """The pretrained folder is missing, empty or incomplete."""


class PretrainedManifestMismatchError(RuntimeError):
    """The pretrained folder was generated with other parameters than the current run."""


def build_pretraining_fingerprint(
        dataset_version: DatasetVersion,
        dataset_fingerprint: dict[str, Any],
        models_cfg: list[dict],
        batch_size: int,
        extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the parameter set that fully defines a set of pretrained models.

    Args:
        dataset_version: Dataset the models are pretrained on.
        dataset_fingerprint: Split-defining dataset params (see the dataset adapter).
        models_cfg: The ``model_params["models"]`` list, each entry
            ``{version: {model_params, lr, weight_decay, max_epochs, patience,
            rul_target_standardization}}``, in ensemble order.
        batch_size: Training batch size of the initial models.
        extra: Dataset-specific extra keys (optional).

    Returns:
        A JSON-normalised dict (round-tripped through ``json``), so it compares equal to the
        same fingerprint read back from a manifest.

    Raises:
        ValueError: If a model entry is malformed.
        KeyError: If a model entry misses one of the fingerprint fields.
    """
    models = []
    for idx, entry in enumerate(models_cfg):
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(f"models[{idx}] must be a single-key dict {{model_version: {{...}}}}, got {entry!r}.")
        (version, inner), = entry.items()
        missing = [field for field in _MODEL_FINGERPRINT_FIELDS if field not in inner]
        if missing:
            raise KeyError(f"models[{idx}].{version} is missing {missing}")
        models.append({"version": version, **{field: inner[field] for field in _MODEL_FINGERPRINT_FIELDS}})

    fingerprint = {
        "dataset_version": dataset_version.value,
        "dataset": dataset_fingerprint,
        "batch_size": batch_size,
        "models": models,
        "extra": extra or {},
    }
    return json.loads(json.dumps(fingerprint))


def generate_pretrained_models(
        output_dir: str,
        fingerprint: dict[str, Any],
        module_builders: list[Callable[[], LightningModule]],
        version_strs: list[str],
        max_epochs: list[int],
        patiences: list[int],
        batch_size: int,
        failure_data: torch.Tensor,
        failure_label: torch.Tensor,
        val_data: torch.Tensor | None,
        val_label: torch.Tensor | None,
        log_path: str | None = None,
) -> list[LightningModule] | None:
    """Train the initial models on the failure data and save them with their manifest.

    Must be called right after the same seeding / data loading / model creation as a training
    run (see the module docstring), so the global torch RNG is in the same state.

    Args:
        output_dir: Folder to write ``initial_model_{i}_{version}.pth`` files and the manifest to.
        fingerprint: From :func:`build_pretraining_fingerprint`.
        module_builders: Callables returning a fresh ``LightningModule``, one per model.
        version_strs: Architecture name per model.
        max_epochs: Max epochs per model.
        patiences: Early-stopping patience per model.
        batch_size: Training batch size.
        failure_data: Training features (uncensored / failure rows).
        failure_label: Training targets (uncensored / failure rows).
        val_data: Validation features.
        val_label: Validation targets.
        log_path: Optional log file to append milestones to.

    Returns:
        The trained modules, or ``None`` when the folder already holds the same pretrained
        models (nothing is trained then).

    Raises:
        PretrainedManifestMismatchError: If the folder is not empty and does not hold a complete
            set of pretrained models generated with exactly this fingerprint.
    """
    number_of_models = len(module_builders)
    if not (len(version_strs) == len(max_epochs) == len(patiences) == number_of_models):
        raise ValueError(
            f"module_builders, version_strs, max_epochs and patiences must all have length {number_of_models}.")

    def log(message: str) -> None:
        print(message)
        if log_path is not None:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(message + "\n")

    if os.path.isdir(output_dir) and len(os.listdir(output_dir)) > 0:
        problems, _ = _check_folder(output_dir, fingerprint)
        if problems:
            raise PretrainedManifestMismatchError(
                f"{output_dir} is not empty and does not hold pretrained models generated with the "
                f"current parameters:\n" + "\n".join(problems) +
                "\nUse another --pretrained-model-dir, or empty this folder to regenerate it.")
        log(f"Pretrained models in {output_dir} were already generated with these parameters. Nothing to do.")
        return None

    # Replay of ``setup_training_builder``: the training code snapshots one initial weight set
    # per model before pretraining. The snapshot is unused here, but the builds draw from the
    # global torch RNG and are what make the weights below identical to the in-process ones.
    for builder in module_builders:
        builder()

    initial_models: list[LightningModule] = []
    for model_index in range(number_of_models):
        log(f"Initial training of model {model_index} named {version_strs[model_index]} "
            f"on {len(failure_data)} failure samples...")

        # Every model is built, although only one snapshot is used: each build draws from the
        # global torch RNG, so skipping the others would change the initial weights, shuffling
        # and dropout that follow, and runs would no longer reproduce earlier results.
        initial_state_dicts = []
        for builder in module_builders:
            template = builder()
            initial_state_dicts.append(
                {k: v.detach().cpu().clone() for k, v in template.state_dict().items()}
            )

        spec = TrainingSpec(
            module_builder=module_builders[model_index],
            initial_state_dict=initial_state_dicts[model_index],
            max_epochs=max_epochs[model_index],
            patience=patiences[model_index],
            batch_size=batch_size,
            shuffle=True,
            train_x=failure_data.detach().cpu(),
            train_y=failure_label.detach().cpu(),
            val_x=val_data.detach().cpu() if val_data is not None else None,
            val_y=val_label.detach().cpu() if val_label is not None else None,
            is_censored=None,
            lower_bound=None,
            use_cotraining_survival_loss=False,
        )
        initial_models.append(train_module_from_spec(spec))

    os.makedirs(output_dir, exist_ok=True)
    model_files = []
    for index, (module, version_str) in enumerate(zip(initial_models, version_strs)):
        name = _model_file_name(index, version_str)
        torch.save(module, os.path.join(output_dir, name))
        model_files.append(name)

    # Written last: a crash before this point never leaves a folder that looks valid.
    with open(os.path.join(output_dir, PRETRAINING_MANIFEST), "w", encoding="utf-8") as f:
        json.dump(
            {
                "format_version": MANIFEST_FORMAT_VERSION,
                "fingerprint": fingerprint,
                "model_files": model_files,
            },
            f,
            indent=2,
        )
    log(f"Pretrained models and manifest saved to {output_dir}")

    return initial_models


def load_pretrained_models(
        pretrained_dir: str,
        expected_fingerprint: dict[str, Any],
        regenerate_command: str,
        allow_model_subset: bool = False,
) -> list[LightningModule]:
    """Load pretrained models, checking they were generated with the current parameters.

    Never trains anything.

    Args:
        pretrained_dir: Folder written by :func:`generate_pretrained_models`.
        expected_fingerprint: Fingerprint of the current run (:func:`build_pretraining_fingerprint`).
        regenerate_command: Command that generates the right pretrained models, shown in errors.
        allow_model_subset: If ``True`` (what the co-training ensemble uses), the
            folder may hold more models than the run uses: each model of the run is matched to a
            distinct folder model of the same architecture with identical parameters, and only
            those are checked and loaded. If ``False``, the folder must hold exactly the run's
            models, in the same order. The dataset params and batch size are always checked in
            full.

    Returns:
        One ``LightningModule`` per model of the run, in the run's order.

    Raises:
        PretrainedModelsNotFoundError: If the folder is missing or empty.
        PretrainedManifestMismatchError: If the manifest is missing, from the old format, has
            other parameters, or a model file is missing.
    """
    how_to_fix = (
        f"Generate the pretrained models first with:\n    {regenerate_command}\n"
        f"(its pretraining config must have the same dataset_params and models as this run), "
        f"or point --pretrained-model-dir at a folder generated with these parameters.")

    if not os.path.isdir(pretrained_dir) or len(os.listdir(pretrained_dir)) == 0:
        raise PretrainedModelsNotFoundError(
            f"No pretrained models in {pretrained_dir}. Training no longer generates them.\n{how_to_fix}")

    problems, selected_indices = _check_folder(pretrained_dir, expected_fingerprint, allow_model_subset)
    if problems:
        raise PretrainedManifestMismatchError(
            f"The pretrained models in {pretrained_dir} do not match this run:\n" +
            "\n".join(problems) + f"\n{how_to_fix}")

    model_files = _read_manifest(pretrained_dir)["model_files"]
    print(f"Loading the pretrained models from {pretrained_dir}...")
    models = []
    for index in selected_indices:
        print(f"\tLoading {model_files[index]}")
        models.append(torch.load(os.path.join(pretrained_dir, model_files[index]), weights_only=False))
    return models


def _model_file_name(index: int, version_str: str) -> str:
    """File name of one pretrained model; the index avoids clashes between equal architectures."""
    return f"initial_model_{index}_{version_str}.pth"


def _read_manifest(folder: str) -> dict | None:
    """Return the manifest of ``folder``, or ``None`` if there is none."""
    path = os.path.join(folder, PRETRAINING_MANIFEST)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _check_folder(
        folder: str,
        expected_fingerprint: dict[str, Any],
        allow_model_subset: bool = False,
) -> tuple[list[str], list[int]]:
    """Check ``folder`` against ``expected_fingerprint``.

    Args:
        folder: Pretrained folder.
        expected_fingerprint: Fingerprint of the current run.
        allow_model_subset: Match the run's models to a subset of the folder's models (see
            :func:`load_pretrained_models`) instead of requiring exactly the same models.

    Returns:
        ``(problems, selected_indices)``: why the folder does not fit (empty if it does), and the
        index in the folder's ``model_files`` of each model of the run, in the run's order.
    """
    manifest = _read_manifest(folder)
    if manifest is None:
        return [f"  no {PRETRAINING_MANIFEST} in the folder"], []
    if manifest.get("format_version") != MANIFEST_FORMAT_VERSION:
        return [f"  {PRETRAINING_MANIFEST} has the old format (it lacks the pretraining parameters); "
                f"the models must be regenerated with the pretraining script"], []

    stored_fingerprint = manifest.get("fingerprint", {})
    model_files = manifest.get("model_files", [])

    if allow_model_subset:
        problems = _diff_fingerprints(
            {k: v for k, v in stored_fingerprint.items() if k != "models"},
            {k: v for k, v in expected_fingerprint.items() if k != "models"},
        )
        if problems:
            problems = ["  parameter differences (pretrained folder -> current run):"] + problems
        model_problems, selected_indices = _select_models(
            stored_fingerprint.get("models", []), expected_fingerprint.get("models", []))
        problems += model_problems
        if problems:
            return problems, []
    else:
        problems = _diff_fingerprints(stored_fingerprint, expected_fingerprint)
        if problems:
            return ["  parameter differences (pretrained folder -> current run):"] + problems, []
        selected_indices = list(range(len(model_files)))

    missing = [model_files[i] for i in selected_indices
               if not os.path.exists(os.path.join(folder, model_files[i]))]
    if missing:
        return [f"  missing model file(s): {missing}"], []
    return [], selected_indices


def _select_models(stored_models: list[dict], expected_models: list[dict]) -> tuple[list[str], list[int]]:
    """Match each expected model to a distinct stored model of the same architecture and parameters.

    Args:
        stored_models: The ``models`` of the folder's fingerprint.
        expected_models: The ``models`` of the current run's fingerprint.

    Returns:
        ``(problems, selected_indices)``: the reasons some model could not be matched (empty if
        all were), and the index of the stored model chosen for each expected model.
    """
    available = [m.get("version") for m in stored_models]
    problems: list[str] = []
    selected: list[int] = []
    for j, expected in enumerate(expected_models):
        version = expected.get("version")
        candidates = [i for i, stored in enumerate(stored_models)
                      if stored.get("version") == version and i not in selected]
        exact = [i for i in candidates if stored_models[i] == expected]
        if exact:
            selected.append(exact[0])
        elif candidates:
            problems.append(f"  model {j} ({version}) differs from the folder's {version} model "
                            f"(models[{candidates[0]}]) (pretrained folder -> current run):")
            problems += _diff_fingerprints(stored_models[candidates[0]], expected)
        else:
            problems.append(f"  model {j} ({version}): no unused {version} model in the folder "
                            f"(folder models: {available})")
    return problems, selected


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts/lists into ``{"a.b[0].c": leaf}``."""
    if isinstance(value, dict):
        flat: dict[str, Any] = {}
        for key, sub in value.items():
            flat.update(_flatten(sub, f"{prefix}.{key}" if prefix else str(key)))
        return flat if flat else {prefix: value}
    if isinstance(value, list) and value and any(isinstance(v, (dict, list)) for v in value):
        flat = {}
        for index, sub in enumerate(value):
            flat.update(_flatten(sub, f"{prefix}[{index}]"))
        return flat
    return {prefix: value}


def _diff_fingerprints(stored: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """Key-by-key differences between two fingerprints, as readable lines."""
    stored_flat, current_flat = _flatten(stored), _flatten(current)
    missing = object()
    lines = []
    for key in sorted(set(stored_flat) | set(current_flat)):
        a, b = stored_flat.get(key, missing), current_flat.get(key, missing)
        if a != b:
            a_str = "<absent>" if a is missing else repr(a)
            b_str = "<absent>" if b is missing else repr(b)
            lines.append(f"    {key}: {a_str} -> {b_str}")
    return lines
