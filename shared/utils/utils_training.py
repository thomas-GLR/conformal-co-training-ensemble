"""Shared from-scratch training primitive.

Used by :class:`~models.ConformalCoTrainingEnsemble.ConformalCoTrainingEnsemble`
and the pretrained initial models, so there is exactly one training code path.

This module deliberately imports nothing from the project, so ``models`` can import it without
creating an import cycle.
"""

import shutil
import tempfile
from dataclasses import dataclass
from typing import Callable

import torch
from lightning import LightningModule, Trainer
from lightning.pytorch import callbacks
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class TrainingSpec:
    """Description of one from-scratch training.

    :param module_builder: Callable returning a *fresh* ``LightningModule``.
    :param initial_state_dict: CPU ``state_dict`` loaded into the freshly built module
        before training, so every from-scratch training starts from identical weights.
    :param max_epochs: Maximum training epochs.
    :param patience: ``EarlyStopping`` patience (monitors ``val_loss``).
    :param batch_size: Training/validation batch size.
    :param shuffle: Whether to shuffle the training ``DataLoader``.
    :param train_x: Training features (CPU tensor).
    :param train_y: Training targets (CPU tensor).
    :param val_x: Optional validation features for early stopping / checkpointing.
    :param val_y: Optional validation targets.
    :param is_censored: Optional per-row censoring flag (CPU tensor), row-aligned with
        ``train_x``/``train_y``. When given together with ``lower_bound``, the training batches
        carry both so ``BasicLightningModule.training_step`` can apply a survival loss instead
        of plain MSE.
    :param lower_bound: Optional per-row survival lower bound (CPU tensor), see ``is_censored``.
    :param use_cotraining_survival_loss: When ``True`` (together with ``is_censored``/
        ``lower_bound``), the module applies ``cotraining_ensemble_survival_loss_function``.
    :param cotraining_survival_loss_lambda: Forwarded to the module's
        ``cotraining_survival_loss_lambda`` (only meaningful with ``use_cotraining_survival_loss``).
    """

    module_builder: Callable[[], LightningModule]
    initial_state_dict: dict[str, torch.Tensor]
    max_epochs: int
    patience: int
    batch_size: int
    shuffle: bool
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor | None = None
    val_y: torch.Tensor | None = None
    is_censored: torch.Tensor | None = None
    lower_bound: torch.Tensor | None = None
    use_cotraining_survival_loss: bool = False
    cotraining_survival_loss_lambda: float = 1.0


def train_module_from_spec(spec: TrainingSpec) -> LightningModule:
    """Train one model from scratch and return it.

    Builds a fresh module via ``spec.module_builder()``, loads ``spec.initial_state_dict``,
    fits it with a fresh ``Trainer`` (``EarlyStopping`` + ``ModelCheckpoint`` on ``val_loss``
    in a temporary directory, always removed) and reloads the best checkpoint.

    :param spec: The training description.
    :return: A fresh ``LightningModule`` on CPU holding the trained weights.
    """
    model = spec.module_builder()
    model.load_state_dict(spec.initial_state_dict)

    # Select the survival loss BasicLightningModule.training_step applies to the 4-element
    # (x, y, is_censored, lower_bound) batch below. The shared module_builder always constructs
    # with the module's constructor default, so only this job's instance is affected.
    if hasattr(model, "use_cotraining_ensemble_survival_loss_function"):
        model.use_cotraining_ensemble_survival_loss_function = spec.use_cotraining_survival_loss
        model.cotraining_survival_loss_lambda = spec.cotraining_survival_loss_lambda

    if spec.is_censored is not None and spec.lower_bound is not None:
        train_dataset = TensorDataset(spec.train_x, spec.train_y, spec.is_censored, spec.lower_bound)
    else:
        train_dataset = TensorDataset(spec.train_x, spec.train_y)
    train_loader = DataLoader(
        train_dataset,
        batch_size=spec.batch_size,
        shuffle=spec.shuffle,
    )
    val_loader = None
    if spec.val_x is not None and spec.val_y is not None:
        val_loader = DataLoader(TensorDataset(spec.val_x, spec.val_y), batch_size=spec.batch_size)

    ckpt_dir = tempfile.mkdtemp(prefix="training_ckpt_")
    try:
        early_stop_callback = callbacks.EarlyStopping(
            monitor="val_loss",
            min_delta=0.00,
            patience=spec.patience,
            verbose=False,
            mode="min",
        )
        checkpoint_callback = callbacks.ModelCheckpoint(
            dirpath=ckpt_dir,
            monitor="val_loss",
            filename="best-{epoch:02d}-{val_loss:.4f}",
            save_top_k=1,
            mode="min",
        )

        trainer = Trainer(
            default_root_dir=ckpt_dir,
            accelerator="auto",
            max_epochs=spec.max_epochs,
            callbacks=[early_stop_callback, checkpoint_callback],
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
        )
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

        # Reload the best checkpoint (best monitored val_loss) instead of last-epoch weights.
        best_model_path = getattr(checkpoint_callback, "best_model_path", "")
        if best_model_path:
            device = next(model.parameters()).device
            checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["state_dict"])
    finally:
        shutil.rmtree(ckpt_dir, ignore_errors=True)

    # Rebuild a clean module so no Trainer state is carried over to the caller.
    trained_module = spec.module_builder()
    trained_module.load_state_dict({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    return trained_module
