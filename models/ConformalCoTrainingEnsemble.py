import csv
import gc
import os
import time
from collections import OrderedDict
from typing import Callable

import numpy as np
import sklearn
import torch
import torch.nn as nn
from crepes import WrapRegressor
from crepes.extras import DifficultyEstimator, MondrianCategorizer
from lightning import LightningModule
from sklearn.isotonic import IsotonicRegression

from enums import DatasetVersion
from shared.utils.utils_training import TrainingSpec, train_module_from_spec


class _TorchRegressorAdapter:
    """Minimal sklearn-style learner exposing only ``predict`` for ``crepes.WrapRegressor``.

    ``WrapRegressor``/``DifficultyEstimator`` only ever call ``learner.predict(X)`` (never
    ``.fit``) and work with 2-D numpy arrays, whereas the wrapped torch model expects a
    ``(N, seq_len, n_features)`` tensor. This adapter bridges the two: it reshapes the
    flattened features back to the model layout, runs the model and returns a 1-D numpy array
    aligned with the numpy labels crepes uses for residuals.
    """

    def __init__(
            self,
            predict_fn: Callable[[LightningModule, torch.Tensor], torch.Tensor],
            model: LightningModule,
            seq_len: int,
            n_features: int,
    ) -> None:
        self._predict_fn = predict_fn
        self._model = model
        self._seq_len = seq_len
        self._n_features = n_features

    def predict(self, X: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(X, dtype=np.float32))
        x = x.view(-1, self._seq_len, self._n_features)
        preds = self._predict_fn(self._model, x)
        return preds.detach().cpu().numpy().reshape(-1)


class ConformalCoTrainingEnsemble:
    """
    Confidence-based co-training ensemble (v2).

    Instead of measuring, for every candidate censored unit, how much a retrained
    model improves on the labelled set (the expensive "delta" of ``CoTrainingEnsemble``), this
    version ranks censored units by the *width* of a conformal prediction interval produced with
    ``crepes``. Each already-trained model is wrapped in a normalized conformal regressor
    (calibrated on the validation set with a kNN ``DifficultyEstimator`` so widths vary per unit);
    a narrower interval means the model is more confident about that unit. Models are then
    retrained from scratch with the newly pseudo-labelled units.
    """

    def __init__(
            self,
            models: list[nn.Module],
            weights: list[float] | None = None,
            verbose: int = 0,
            dataset_version: DatasetVersion = DatasetVersion.SCANIA,
            confidence: float = 0.95,
            inference_batch_size: int | None = None,
            confidence_width_threshold: float | None = None,
            monotone_residual_weight: float = 1.0,
            cotraining_survival_loss_lambda: float = 1.0,
            use_mondrian_categorizer: bool = False,
            mondrian_no_bins: int = 10,
            use_cps: bool = False,
            difficulty_estimator_k: int = 25,
    ):
        """
        :param models: list[nn.Module]
            The models that will be used in the co-training ensemble.
        :param weights: list[float] | None
            Optional pre-defined weights for each model.
        :param verbose: int
            Verbosity level. 0 = silent, 1 = key decisions, 2 = full per-candidate details.
        :param confidence: float
            Confidence level in ``(0, 1)`` passed to ``crepes`` when building the conformal
            prediction intervals used to score censored units. Higher confidence produces
            wider intervals. Defaults to ``0.95``.
        :param inference_batch_size: int | None
            If set, ``_predict`` runs forward passes in chunks of this many samples instead of
            feeding the whole tensor to the model at once. This caps peak (host/GPU) memory to
            ``O(batch)`` during the conformal scoring and per-stage metrics, which is what keeps
            the run within a small (e.g. Colab T4, 12.7 GB RAM) budget. ``None`` keeps the
            legacy single-shot behavior. Numerically identical either way.
        :param confidence_width_threshold: float | None
            Optional cutoff on a unit's confidence-interval width. A model's candidate whose width exceeds
            this threshold is dropped entirely for that iteration -- it can never be selected
            nor offered as a pseudo-label source to a peer, mirroring how the survival-bound
            validity filter *drops* (rather than corrects) an invalid prediction. If every
            model's candidate for a unit is dropped this way, the unit is simply absent from
            this iteration's pool. ``None`` (default) disables the filter. Must be ``> 0`` when
            given.
        :param monotone_residual_weight: float
            Weight ``lambda`` of the residual term in the blended selection score
            ``width_norm + lambda * residual_norm`` (both terms per-model normalized). ``0``
            disables the residual term (the monotone projection still cleans the injected
            labels but selection stays width-only).
        :param cotraining_survival_loss_lambda: float
            Weight of the pseudo-label MSE term in
            ``cotraining_ensemble_survival_loss_function``, used by every co-training
            iteration (not by Initial training). Must be ``>= 0``.
        :param use_mondrian_categorizer: bool
            When ``True``, every ``crepes`` conformal regressor built by
            ``_build_calibrated_regressor`` (censored-unit scoring) is additionally Mondrian: a
            ``crepes.extras.MondrianCategorizer`` is fit on the model's training features using
            its already-fitted ``DifficultyEstimator`` (``mondrian_no_bins`` categories) and
            passed as ``mc=`` to ``WrapRegressor.calibrate``, so calibration is done per-bin on
            top of being normalized. ``False`` (default) keeps calibration purely normalized
            (no Mondrian categories).
        :param mondrian_no_bins: int
            Number of Mondrian categories (``no_bins=`` passed to
            ``MondrianCategorizer.fit``). Only used when ``use_mondrian_categorizer`` is
            ``True``. Must be ``>= 2``.
        :param use_cps: bool
            When ``True``, every ``crepes`` conformal regressor is calibrated as a
            ``ConformalPredictiveSystem`` instead of a ``ConformalRegressor`` (``cps=True``
            passed to ``WrapRegressor.calibrate``). ``predict_int``/``predict_p`` dispatch on
            whichever was fitted, so no other call site needs to change. ``False`` (default)
            keeps the legacy ``ConformalRegressor``.
        :param difficulty_estimator_k: int
            Number of nearest neighbors (``k=`` passed to ``DifficultyEstimator.fit``) used to
            compute each instance's normalized difficulty score. ``DifficultyEstimator`` is
            always used (never optional) regardless of the other conformal-calibration flags
            above. Must be a positive integer. Defaults to ``25`` (``crepes``'s own default).
        """
        if weights is not None and len(models) != len(weights):
            raise ValueError("The number of weights must be the same as the number of models.")

        if not (0 < confidence < 1):
            raise ValueError("confidence must be in the range (0, 1).")

        if monotone_residual_weight < 0:
            raise ValueError("monotone_residual_weight must be non-negative.")

        if confidence_width_threshold is not None and confidence_width_threshold <= 0:
            raise ValueError("confidence_width_threshold must be positive when provided.")

        if cotraining_survival_loss_lambda < 0:
            raise ValueError("cotraining_survival_loss_lambda must be non-negative.")

        if difficulty_estimator_k <= 0:
            raise ValueError("difficulty_estimator_k must be a positive integer.")

        if mondrian_no_bins < 2:
            raise ValueError("mondrian_no_bins must be an integer >= 2.")

        self.models = models
        self.number_of_models = len(self.models)
        self.lightning_modules = None
        self.dataset_version = dataset_version
        self.batchs_size = None
        self.shuffle_dataloaders = None
        self.weights = weights
        self.verbose = verbose
        self.confidence = confidence
        self._inference_batch_size = inference_batch_size
        self.confidence_width_threshold = confidence_width_threshold
        self.monotone_residual_weight = monotone_residual_weight
        self.cotraining_survival_loss_lambda = cotraining_survival_loss_lambda
        self.use_mondrian_categorizer = use_mondrian_categorizer
        self.mondrian_no_bins = mondrian_no_bins
        self.use_cps = use_cps
        self.difficulty_estimator_k = difficulty_estimator_k

        # Builder-style config (set through setup_training_builder).
        self.module_builders: list[Callable[[], LightningModule]] | None = None
        self.max_epochs: list[int] | None = None
        self.patiences: list[int] | None = None
        self._initial_state_dicts: list[dict[str, torch.Tensor]] | None = None
        self._configured: bool = False

        # Optional path to a .txt log file (set by ``train``). When not None, every
        # ``_log`` message is appended to it regardless of ``verbose``.
        self._log_file_path: str | None = None

        # Wall-clock bookkeeping (seconds), filled by ``train``. Read by the
        # Scania entry points to report the run duration in ``<model_version>-scania.csv``.
        # ``_initial_train_durations`` holds one entry per model for Initial training, and is a
        # list of ``None`` when Initial training was skipped because pretrained models were
        # injected (nothing was trained, only reloaded from disk).
        self.training_duration_seconds: float | None = None
        self.iteration_durations_seconds: list[float] = []
        self._initial_train_durations: list[float | None] = []

    @property
    def average_iteration_duration_seconds(self) -> float | None:
        """Mean wall-clock duration (seconds) of one co-training iteration.

        Returns:
            The average of :attr:`iteration_durations_seconds`, or ``None`` when no iteration
            completed (e.g. ``train`` has not run yet, or it stopped early before the first
            iteration finished).
        """
        if not self.iteration_durations_seconds:
            return None
        return sum(self.iteration_durations_seconds) / len(self.iteration_durations_seconds)

    def _log(self, level: int, message: str) -> None:
        if self.verbose >= level:
            print(message)
        # When a log file is configured, capture every message regardless of level;
        # append-per-call keeps it crash-safe and needs no file-handle lifecycle.
        if self._log_file_path is not None:
            with open(self._log_file_path, "a", encoding="utf-8") as f:
                f.write(message + "\n")

    def setup_training_builder(
            self,
            module_builders: list[Callable[[], LightningModule]],
            max_epochs: list[int],
            patiences: list[int],
            batchs_size: list[int],
            shuffle_dataloaders: list[bool],
    ) -> None:
        r"""Setup **builder-style** training.

        A fresh module is built from a builder, its initial weights are pinned to a
        one-time snapshot, and the ``Trainer`` is built internally. Each list has one entry per
        model (same order as ``models``).

        Args:
            module_builders: Callables each returning a *fresh* ``LightningModule``.
            max_epochs: Max training epochs per model.
            patiences: ``EarlyStopping`` patience per model.
            batchs_size: Batch size used to train each model.
            shuffle_dataloaders: Whether to shuffle each training ``DataLoader``.

        Raises:
            ValueError: If a list does not have one entry per model.
        """
        model_number = len(self.models)
        if (len(module_builders) != model_number or len(max_epochs) != model_number
                or len(patiences) != model_number or len(batchs_size) != model_number
                or len(shuffle_dataloaders) != model_number):
            raise ValueError(
                f"module_builders, max_epochs, patiences, batchs_size and shuffle_dataloaders "
                f"must all have length {model_number}.")

        self.module_builders = module_builders
        self.max_epochs = max_epochs
        self.patiences = patiences
        self.batchs_size = batchs_size
        self.shuffle_dataloaders = shuffle_dataloaders

        # Snapshot one initial weight set per model so every from-scratch training starts from
        # identical weights.
        self._initial_state_dicts = []
        for builder in module_builders:
            template = builder()
            self._initial_state_dicts.append(
                {k: v.detach().cpu().clone() for k, v in template.state_dict().items()}
            )

        self._configured = True

    def train(
            self,
            iterations: int,
            suspension_pool_size: float,
            add_ratio: float,
            failure_data: torch.Tensor,
            failure_label: torch.Tensor,
            suspension_data: torch.Tensor,
            suspension_ids: torch.Tensor,
            val_data: torch.Tensor,
            val_label: torch.Tensor,
            calib_data: torch.Tensor | None = None,
            calib_label: torch.Tensor | None = None,
            suspension_lower_bounds: torch.Tensor | None = None,
            suspension_time_steps: torch.Tensor | None = None,
            test_data: torch.Tensor | None = None,
            test_label: torch.Tensor | None = None,
            score_callback: Callable[[DatasetVersion, torch.Tensor, torch.Tensor], float] | None = None,
            weight_callback: Callable[[torch.Tensor, torch.Tensor], float] | None = None,
            weight_mode: str = "min",
            metrics_file: str | None = None,
            log_file: str | None = None,
            pretrained_models: list[LightningModule] | None = None,
            pretrained_models_datasets: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
            pool_seed: int | None = None,
    ) -> None:
        r"""The train algorithm for co-training ensemble v2.

        Each iteration scores **all** remaining censored units with a conformal prediction
        interval per model (calibrated on the validation set), normalizes each model's widths by
        its own median (widths aren't comparable across models, since each calibrates its own
        regressor), selects for every model the unit whose average normalized width across the
        *other* models is smallest (most confident), and retrains all models from scratch on
        their newly pseudo-labelled data.

        Args:
            failure_data:
                The features of failure data.
            failure_label:
                The target of failure data.
            suspension_data:
                The suspension data.
            suspension_ids:
                The ids of each different individual who are censored.
            iterations:
                The number of iteration for training models on suspension data
            suspension_pool_size:
                Fraction (in ``(0, 1]``) of the total censored units to draw at random as the
                candidate pool each iteration. ``>= 1.0`` means the whole remaining set is used.
                The pool is re-sampled every iteration so the same units are not always scored
                (also avoids scoring every remaining unit's conformal interval each iteration).
            add_ratio:
                Fraction (in ``(0, 1]``) of the sampled pool to actually add per iteration. The
                per-iteration add count is ``max(1, round(add_ratio * pool_size))`` units, shared
                across all models and handed out round-robin (with a rotating starting model) so no
                single model consistently gets first pick of the most confident censored units.
            val_data:
                Validation features. Required: used for early stopping / best-checkpoint
                selection during every training call, for the per-stage ensemble weighting/
                reporting, and as the fallback calibration set for the conformal regressors
                when ``calib_data`` is not given.
            val_label:
                Validation labels associated with ``val_data``. Required.
            calib_data:
                Optional features for a calibration set kept separate from ``val_data``. When
                given (together with ``calib_label``), the conformal regressors are calibrated
                on this set instead of ``val_data``, avoiding the anti-conservative (too-narrow)
                intervals that result from calibrating on the same data used for early-stopping
                model selection. Falls back to ``val_data`` when ``None`` (legacy behavior).
            calib_label:
                Calibration labels associated with ``calib_data``. Required together with
                ``calib_data``.
            suspension_lower_bounds:
                Per-window survival lower bounds for the censored data, row-aligned with
                ``suspension_data`` / ``suspension_ids`` (shape ``(N,)`` or ``(N, 1)``;
                value = time observed until end of study, so a model's predicted RUL should be
                ``>=`` it). Required. Each unit's projected pseudo-labels are clipped up to its
                bound, the survival loss of every iteration uses it, and it drives a hard
                validity filter on unit selection: a peer model's pseudo-label is never used as
                a selection source if it falls below the unit's bound at any window, and a unit
                is not added to any model's dataset this round if every peer's prediction is
                invalid (both cases are logged).
            suspension_time_steps:
                Per-window time steps for the censored data, row-aligned with
                ``suspension_data`` / ``suspension_ids`` (shape ``(N,)`` or ``(N, 1)``, ordered
                oldest -> newest within each unit). Required: the local time gap ``Delta t``
                between a unit's windows becomes the ``sample_weight`` of its isotonic
                projection.
            test_data:
                Optional test features used only for the per-stage metrics logged to
                ``metrics_file``. Never used for training or model selection.
            test_label:
                Optional test labels associated with ``test_data``.
            score_callback:
                Score reported per model, averaged and for the weighted ensemble in the
                ``test_score`` columns of the metrics file (e.g. the Scania score). Only
                used for reporting, never for weighting. Required when metrics logging is
                enabled.
            weight_callback:
                Score used to compute the per-stage ensemble weights on the validation
                set (e.g. RMSE). Should match the callback the caller passes to
                ``calculate_weights`` (lower is better for ``weight_mode="min"``).
                Required when metrics logging is enabled.
            weight_mode:
                "min" or "max", passed to ``_compute_weights`` when deriving the
                per-stage ensemble weights (defaults to "min").
            metrics_file:
                Optional path to a ``.csv`` file. When given (together with the test
                set, the validation set, ``score_callback`` and ``weight_callback``),
                per-stage metrics
                are appended: one row after the initial training, one after each
                iteration that retrains, and one final row. Enables metrics logging.
            log_file:
                Optional path to a ``.txt`` file. When given, every log message is
                appended to it regardless of ``verbose`` (stdout still follows
                ``verbose``). The path stays active on the instance after ``train``
                returns, so logs from a subsequent ``calculate_weights`` call are
                captured too.
            pretrained_models:
                Optional already-trained module per model (one entry per model, same order as
                ``models``), typically produced by an earlier
                :meth:`pretrain_initial_models` call. When given, **Initial training is
                skipped** and these modules are used as the iteration-0 state; must be passed
                together with ``pretrained_models_datasets``. This is what lets a hyperparameter
                sweep run every configuration against byte-identical starting models instead of
                retraining them each time (so a difference in the results is attributable to the
                hyperparameters, not to a different random initialization).
            pretrained_models_datasets:
                Each pretrained model's own ``(x, y)`` training split (the second element returned
                by :meth:`pretrain_initial_models`). Required together with ``pretrained_models``.
            pool_seed:
                Optional seed for a **dedicated** RNG used only to draw the per-iteration censored
                candidate pool. With it, the sequence of pools is reproducible across runs — the
                pool still differs from one iteration to the next, but iteration ``i`` draws the
                same units in every run — because the generator is isolated from the global RNG,
                which model training advances by a different amount depending on the configuration.
                ``None`` (default) keeps using the global RNG.

        Note:
            On return, :attr:`training_duration_seconds` holds this call's wall-clock duration and
            :attr:`iteration_durations_seconds` one entry per completed iteration (see
            :attr:`average_iteration_duration_seconds`). The finer-grained per-model conformal and
            training durations are written to ``metrics_file`` rather than kept in memory.
        """
        self._log_file_path = log_file

        self._check_if_training_is_possible()

        if pretrained_models is None and pretrained_models_datasets is not None:
            raise ValueError(
                "pretrained_models and pretrained_models_datasets must be provided together if pretrained_models_datasets is provided.")
        if pretrained_models is not None:
            if (len(pretrained_models) != self.number_of_models
                    or (pretrained_models_datasets is not None and len(
                        pretrained_models_datasets) != self.number_of_models)):
                raise ValueError(
                    f"pretrained_models and pretrained_models_datasets must both have one entry "
                    f"per model ({self.number_of_models}), got {len(pretrained_models)} and "
                    f"{len(pretrained_models_datasets)}.")

        # The survival loss and the censoring clip need the lower bounds; the time-weighted
        # isotonic projection needs the time steps.
        if suspension_lower_bounds is None or suspension_time_steps is None:
            raise ValueError("suspension_lower_bounds and suspension_time_steps are required.")

        # val_data is mandatory in v2 (early stopping + weighted metrics, and the fallback
        # calibration set when calib_data isn't given).
        if val_data is None or val_label is None:
            raise ValueError(
                "val_data and val_label are required in v2 (used for early stopping / "
                "best-checkpoint selection).")
        if (calib_data is None) != (calib_label is None):
            raise ValueError("calib_data and calib_label must be provided together.")
        # Fall back to the validation set when no dedicated calibration set is given
        # (legacy behavior — see the calib_data/calib_label docstring for the tradeoff).
        calib_data_eff = calib_data if calib_data is not None else val_data
        calib_label_eff = calib_label if calib_label is not None else val_label

        # Per-stage metrics need the test set, the criteria callback and a destination file.
        # Enable only when all are present; if the caller asked for metrics (test_data given)
        # but left something out, fail loudly.
        metrics_enabled = test_data is not None
        if metrics_enabled:
            if test_label is None:
                raise ValueError("test_label must be provided together with test_data.")
            if score_callback is None:
                raise ValueError("score_callback is required to log per-stage metrics (per-model test score).")
            if weight_callback is None:
                raise ValueError("weight_callback is required to log per-stage metrics (per-stage ensemble weights).")
            if metrics_file is None:
                raise ValueError("metrics_file is required to log per-stage metrics.")

        if not (0 < suspension_pool_size <= 1):
            raise ValueError("suspension_pool_size must be a fraction in (0, 1].")
        if not (0 < add_ratio <= 1):
            raise ValueError("add_ratio must be a fraction in (0, 1].")

        self._log(1, f"[CoTraining] Training parameters | "
                     f"confidence_width_threshold: {self.confidence_width_threshold} |"
                     f"monotone_residual_weight: {self.monotone_residual_weight} |"
                     f"cotraining_survival_loss_lambda: {self.cotraining_survival_loss_lambda} |"
                     f"use_mondrian_categorizer: {self.use_mondrian_categorizer} |"
                     f"mondrian_no_bins: {self.mondrian_no_bins} |"
                     f"use_cps: {self.use_cps} |"
                     f"difficulty_estimator_k: {self.difficulty_estimator_k} |"
                     f"pool_seed: {pool_seed}")

        # Wall-clock bookkeeping for this run (see ``training_duration_seconds`` /
        # ``iteration_durations_seconds``). Reset here so a second train() call starts clean.
        train_start = time.perf_counter()
        self.training_duration_seconds = None
        self.iteration_durations_seconds = []

        total_suspension_units = len(torch.unique(suspension_ids))
        # Candidate pool size (a count of units) derived once from the fraction; the actual pool is
        # re-sampled at random from the remaining units every iteration.
        if suspension_pool_size >= 1.0:
            pool_size = total_suspension_units
        else:
            pool_size = max(1, round(suspension_pool_size * total_suspension_units))
        self._log(1, f"[CoTraining] Starting training | models: {self.number_of_models} | "
                     f"failure samples: {len(failure_data)} | "
                     f"censored units: {total_suspension_units} | "
                     f"max iterations: {iterations} | confidence: {self.confidence} | "
                     f"pool fraction: {suspension_pool_size} (size: {pool_size}) | "
                     f"add ratio: {add_ratio}"
                  )

        if pretrained_models is not None:
            # Reusing already-trained models (see the ``pretrained_models`` docstring): every
            # config of a hyperparameter sweep starts from the identical Initial-training result.
            h = list(pretrained_models)

            if pretrained_models_datasets is not None:
                models_datasets = list(pretrained_models_datasets)
            else:
                models_datasets: list[tuple[torch.Tensor, torch.Tensor]] = []

                for j in range(self.number_of_models):
                    models_datasets.append((failure_data, failure_label))

            # Nothing was trained here -- the models only came back from disk -- so the "initial"
            # row reports no training time at all rather than a misleading zero.
            self._initial_train_durations = [None] * self.number_of_models
            self._log(1, f"[CoTraining] Initial training skipped: reusing {len(h)} pretrained "
                         f"model(s) (dataset sizes: {[len(x) for x, _ in models_datasets]}).")
        else:
            h, models_datasets = self.pretrain_initial_models(
                failure_data=failure_data,
                failure_label=failure_label,
                val_data=val_data,
                val_label=val_label,
            )

        # Per-model (is_censored, lower_bound) tensors, row-aligned with models_datasets[j], used
        # to build the from-scratch-retrain batches. Every model starts with failure-only rows
        # (nothing censored is in models_datasets yet), whether just trained or pretrained.
        censoring_info: list[tuple[torch.Tensor, torch.Tensor]] = [
            (torch.zeros(len(x_j), dtype=torch.bool), torch.zeros_like(y_j))
            for x_j, y_j in models_datasets
        ]

        if metrics_enabled:
            self._log_stage_metrics(
                stage="initial",
                h=h,
                models_datasets=models_datasets,
                test_data=test_data,
                test_label=test_label,
                val_data=val_data,
                val_label=val_label,
                score_callback=score_callback,
                weight_callback=weight_callback,
                weight_mode=weight_mode,
                metrics_file=metrics_file,
                train_times=self._initial_train_durations,
            )

        remaining_suspension_ids = torch.unique(suspension_ids)

        # Dedicated pool RNG (see the ``pool_seed`` docstring): kept separate from the global RNG
        # so the pool sequence does not shift with how much randomness model training consumes.
        pool_generator = torch.Generator().manual_seed(pool_seed) if pool_seed is not None else None

        for i in range(iterations):
            iteration_start = time.perf_counter()

            if len(remaining_suspension_ids) == 0:
                self._log(1, f"[CoTraining] Early stop at iteration {i}: no remaining censored units.")
                break

            # Draw a random candidate pool from the remaining units. Re-sampling every iteration
            # means the same units are not always scored, and (unlike scoring all remaining units)
            # it bounds the per-iteration conformal cost.
            pool_size_iter = min(pool_size, len(remaining_suspension_ids))
            shuffled_ids = remaining_suspension_ids[
                torch.randperm(len(remaining_suspension_ids), generator=pool_generator)]
            pool_ids = shuffled_ids[:pool_size_iter]

            self._log(2, f"[CoTraining] --- Iteration {i + 1}/{iterations} | "
                         f"remaining censored units: {len(remaining_suspension_ids)} | "
                         f"pool: {pool_ids.tolist()} ---")

            # Phase 1 — for each model j, build a conformal regressor (calibrated on the
            # validation set) and score every pooled censored unit by the width of the
            # prediction interval at the *mean* width across all of the unit's windows. A unit whose width exceeds
            # confidence_width_threshold (when set) is dropped entirely for this model this
            # iteration. Results are stored in an OrderedDict (sorted by width ascending) so the
            # most confident candidate is always first.
            # Structure:
            #   all_preds[j] = OrderedDict{ unit_id_int -> (unit_id, xu, lu_p, lower, upper, width, residual, raw_lu_p, lb) }
            # (lu_p is the monotone-projected label; raw_lu_p is the pre-projection prediction, kept
            #  for effectiveness logging; lb is the unit's per-window survival lower bound, used by
            #  _voting_censored_data_selection's physical-validity filter)
            all_preds: dict[int, OrderedDict] = {}
            # Per-model duration of the conformal block below, reported in the metrics file.
            conformal_times: list[float | None] = [None] * self.number_of_models

            for j in range(self.number_of_models):
                hj = h[j]
                xj, yj = models_datasets[j]

                self._log(2, f"[CoTraining]   Model {j}: calibrating conformal regressor and "
                             f"scoring {len(pool_ids)} pooled censored units...")

                conformal_start = time.perf_counter()
                wrapper = self._build_calibrated_regressor(hj, failure_data, failure_label, calib_data_eff,
                                                           calib_label_eff)
                if self.use_mondrian_categorizer:
                    diagnostic = self._mondrian_calibration_diagnostic(
                        mc=wrapper.mc,
                        de=wrapper.de,
                        train_x=self._flatten(failure_data),
                        calib_x=self._flatten(calib_data_eff),
                        confidence=self.confidence,
                        use_cps=self.use_cps,
                        no_bins=self.mondrian_no_bins
                    )
                    self._log(0, f"[CoTraining] Iteration {i+1} Model {j} Mondrian: {diagnostic}")

                # Collect each unit's rows, its per-window pseudo-labels, its per-window
                # lower bounds and the window(s) that feed the confidence interval.
                unit_ids = list(pool_ids)
                xus: list[torch.Tensor] = []
                lu_ps: list[torch.Tensor] = []
                lb_us: list[torch.Tensor] = []
                sw_us: list[np.ndarray] = []
                conf_windows: list[torch.Tensor] = []
                for unit_id in unit_ids:
                    mask = (suspension_ids == unit_id)
                    xu = suspension_data[mask]
                    xus.append(xu)
                    lu_ps.append(self._predict(hj, xu))
                    lb_us.append(suspension_lower_bounds[mask])
                    sw_us.append(self._time_gap_sample_weight(suspension_time_steps[mask]))
                    conf_windows.append(xu)

                # One batched conformal call for every window that contributes to a unit's
                # confidence score -> (total_windows, 2) [lower, upper] numpy array (crepes'
                # own return type), split back per unit.
                window_counts = [w.shape[0] for w in conf_windows]
                windows_tensor = torch.cat(conf_windows, dim=0)
                intervals = wrapper.predict_int(
                    self._flatten(windows_tensor), confidence=self.confidence)
                per_unit_intervals = np.split(intervals, np.cumsum(window_counts)[:-1])

                candidates = []
                for idx, unit_id in enumerate(unit_ids):
                    unit_intervals = per_unit_intervals[idx]
                    lower = float(unit_intervals[:, 0].mean())
                    upper = float(unit_intervals[:, 1].mean())
                    width = float((unit_intervals[:, 1] - unit_intervals[:, 0]).mean())

                    # Project this unit's per-window predictions onto a non-increasing (and
                    # lower-bound-clipped) sequence; the projected labels replace the raw
                    # predictions and the residual feeds the selection score.
                    label, residual = self._monotone_project(
                        lu_ps[idx], lb_us[idx], sample_weight=sw_us[idx])
                    # Keep the raw (pre-projection) prediction and the unit's lower bound (for
                    # the physical-validity filter / "wrong RUL" logging) as the last two fields.
                    candidates.append(
                        (unit_id, xus[idx], label, lower, upper, width, residual, lu_ps[idx], lb_us[idx]))

                # Smaller width = more confident, so sort ascending (best candidate first).
                candidates.sort(key=lambda e: e[5])
                all_preds[j] = OrderedDict(
                    (uid.item(), (uid, xu, lu_p, lower, upper, width, residual, raw_lu_p, lb))
                    for uid, xu, lu_p, lower, upper, width, residual, raw_lu_p, lb in candidates
                )
                # Stop the clock before the teardown below: that is memory hygiene, not scoring.
                conformal_times[j] = time.perf_counter() - conformal_start

                if self.verbose >= 2:
                    ranking = [(uid.item(), round(w, 4)) for uid, _, _, _, _, w, _, _, _ in candidates]
                    self._log(2, f"[CoTraining]   Model {j} candidate ranking (most confident first): "
                                 f"{ranking}")

                # Release this model's calibrated regressor (and the fitted kNN
                # DifficultyEstimator + train-set copies it holds) before the next model
                # builds its own, so at most one is alive at a time instead of all four.
                del wrapper, xus, lu_ps, lb_us, sw_us, conf_windows, windows_tensor, intervals, per_unit_intervals, candidates
                gc.collect()

            # Widths are not comparable across models (each model calibrates its own conformal
            # regressor on its own accumulated data), so normalize each model's widths by its
            # own median before comparing them across models. The normalized projection residual
            # is blended in (see _selection_scores).
            width_norm = self._filter_width_candidates(all_preds)
            norm_width: dict[int, dict[int, float]] = self._selection_scores(all_preds, width_norm)

            # Log each model's full unit ranking (most confident first) so it can be checked
            # whether the models agree on which censored units are confident or not.
            self._log_confidence_ranking(norm_width)

            # Phase 2 — hand out a shared per-iteration budget of censored units round-robin
            # over the models, rotating the starting model each iteration so no single model
            # consistently gets first pick of the most confident units. Each model still selects
            # from its peers' scores (co-training); a chosen unit is removed from every model's
            # map so it cannot be reused this iteration. A model may receive more than one unit.
            n_add = max(1, round(add_ratio * len(pool_ids)))
            start = i % self.number_of_models
            # Pure width term (over the full pool) passed only so selection logging can show the
            # score before vs after the residual blend.
            selected_per_model, remaining_suspension_ids, added = self._assign_units_round_robin(
                all_preds=all_preds,
                norm_width=norm_width,
                n_add=n_add,
                start=start,
                remaining_suspension_ids=remaining_suspension_ids,
                width_norm=width_norm,
            )

            if added == 0:
                self._log(1, f"[CoTraining] Early stop at iteration {i + 1}: "
                             f"no censored unit available for any model.")
                break

            # Per-model training duration for this iteration; a model that received no unit is
            # never trained and keeps None (an empty cell in the metrics file).
            train_times: list[float | None] = [None] * self.number_of_models

            for j in range(self.number_of_models):
                if selected_per_model[j]:
                    xj, yj = models_datasets[j]

                    new_xu, new_lu, new_is_censored, new_lb = self._concat_selected_units(selected_per_model[j], yj)

                    train_x = torch.cat([xj, new_xu], dim=0)
                    train_y = torch.cat([yj, new_lu], dim=0)
                    n_added = len(selected_per_model[j])

                    prev_is_censored, prev_lb = censoring_info[j]
                    train_is_censored = torch.cat([prev_is_censored, new_is_censored], dim=0)
                    train_lb = torch.cat([prev_lb, new_lb], dim=0)

                    self._log(1, f"[CoTraining]   Retraining model {j} from scratch | "
                                 f"added {n_added} unit(s) | "
                                 f"dataset size: {len(train_x)} samples")
                    fit_start = time.perf_counter()
                    h[j] = self._fit_from_scratch(
                        j, train_x, train_y, val_data, val_label,
                        is_censored=train_is_censored, lower_bound=train_lb,
                        use_cotraining_survival_loss=True)
                    train_times[j] = time.perf_counter() - fit_start

                    models_datasets[j] = (train_x, train_y)
                    censoring_info[j] = (train_is_censored, train_lb)

            # Closed here, before the metrics below: those are instrumentation (extra forward
            # passes on the val/test sets), not part of the co-training iteration itself.
            iteration_time = time.perf_counter() - iteration_start
            self.iteration_durations_seconds.append(iteration_time)

            if metrics_enabled:
                self._log_stage_metrics(
                    stage=f"iteration_{i + 1}",
                    h=h,
                    models_datasets=models_datasets,
                    test_data=test_data,
                    test_label=test_label,
                    val_data=val_data,
                    val_label=val_label,
                    score_callback=score_callback,
                    weight_callback=weight_callback,
                    weight_mode=weight_mode,
                    metrics_file=metrics_file,
                    conformal_times=conformal_times,
                    train_times=train_times,
                    iteration_time=iteration_time,
                )

            # Drop this iteration's scoring structures (each holds full per-unit tensors)
            # before the next iteration allocates its own, so peak RAM does not accumulate
            # across the 20 iterations.
            del all_preds, norm_width, selected_per_model
            gc.collect()

        if metrics_enabled:
            self._log_stage_metrics(
                stage="final",
                h=h,
                models_datasets=models_datasets,
                test_data=test_data,
                test_label=test_label,
                val_data=val_data,
                val_label=val_label,
                score_callback=score_callback,
                weight_callback=weight_callback,
                weight_mode=weight_mode,
                metrics_file=metrics_file,
            )

        self.training_duration_seconds = time.perf_counter() - train_start
        self._log(1, f"[CoTraining] Training complete in "
                     f"{self.training_duration_seconds:.1f}s "
                     f"({len(self.iteration_durations_seconds)} iteration(s), average "
                     f"{self.average_iteration_duration_seconds or 0.0:.1f}s each).")
        self.lightning_modules = h

    def pretrain_initial_models(
            self,
            failure_data: torch.Tensor,
            failure_label: torch.Tensor,
            val_data: torch.Tensor,
            val_label: torch.Tensor,
    ) -> tuple[list[LightningModule], list[tuple[torch.Tensor, torch.Tensor]]]:
        r"""Run **Initial training**: fit every model from scratch before any censored unit is added.

        This is the block :meth:`train` runs at its start; it is public so a caller can run it
        **once** and then replay :meth:`train` many times from the identical starting models (see
        ``train``'s ``pretrained_models``), which is what makes the configurations of a
        hyperparameter sweep comparable.

        Each model is fitted on the failure data with plain MSE.

        Args:
            failure_data: Features of the failure (labelled) data.
            failure_label: Targets aligned with ``failure_data``.
            val_data: Validation features, for early stopping / best-checkpoint selection.
            val_label: Validation targets aligned with ``val_data``.

        Returns:
            ``(h, models_datasets)`` — the trained module per model, and each model's own
            ``(x, y)`` training split.

            As a side effect, ``self._initial_train_durations`` is reset to this call's per-model
            fit durations (seconds), reported in the ``initial`` row of the per-stage metrics file.
        """
        self._check_if_training_is_possible()

        h: list[LightningModule] = []
        models_datasets: list[tuple[torch.Tensor, torch.Tensor]] = []
        # Per-model Initial-training durations, reported in the "initial" row of the per-stage
        # metrics file. Reset here so a second call does not accumulate.
        self._initial_train_durations = []

        for j in range(self.number_of_models):
            models_datasets.append((failure_data, failure_label))

            self._log(1, f"[CoTraining] Initial training of model {j} on {len(failure_data)} failure samples...")
            fit_start = time.perf_counter()
            h_j = self._fit_from_scratch(j, failure_data, failure_label, val_data, val_label)

            self._initial_train_durations.append(time.perf_counter() - fit_start)
            h.append(h_j)

        self._log(1, f"[CoTraining] Initial training done.")

        return h, models_datasets

    # ------------------------------------------------------------------ #
    # Phase helpers
    # ------------------------------------------------------------------ #

    def _filter_width_candidates(self, all_preds: dict[int, OrderedDict]) -> dict[int, dict[int, float]]:
        """Reject non-finite widths, then filter using fixed finite-pool normalized widths."""
        for j, preds in all_preds.items():
            for uid, entry in list(preds.items()):
                if not np.isfinite(entry[5]):
                    self._log(2, f"[CoTraining] Model {j}: unit {uid} excluded: "
                                 f"non-finite raw width={entry[5]}")
                    del preds[uid]
        widths = self._normalized_widths(all_preds)
        if self.confidence_width_threshold is not None:
            for j, preds in all_preds.items():
                for uid in list(preds):
                    if widths[j][uid] > self.confidence_width_threshold:
                        self._log(2, f"[CoTraining] Model {j}: unit {uid} excluded: "
                                     f"raw width={preds[uid][5]}, normalized width={widths[j][uid]}, "
                                     f"normalized cutoff={self.confidence_width_threshold}")
                        del preds[uid]
                        del widths[j][uid]
        return widths

    def _assign_units_round_robin(
            self,
            all_preds: dict[int, OrderedDict],
            norm_width: dict[int, dict[int, float]],
            n_add: int,
            start: int,
            remaining_suspension_ids: torch.Tensor,
            width_norm: dict[int, dict[int, float]],
    ) -> tuple[list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]], torch.Tensor, int]:
        """Phase 2: hand out a shared per-iteration budget of censored units round-robin.

        Rotating the starting model each iteration so no single model consistently gets first
        pick of the most confident units. A chosen unit is removed from every model's candidate
        and normalized-width maps so it cannot be reused this iteration.

        Returns ``(selected_per_model, remaining_suspension_ids, added)``.
        """
        selected_per_model: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = [
            [] for _ in range(self.number_of_models)
        ]
        added = 0
        slot = 0
        consecutive_failures = 0
        self._log(1, f"[CoTraining]   Adding up to {n_add} unit(s) this iteration "
                     f"(round-robin from model {start}).")
        while added < n_add and consecutive_failures < self.number_of_models:
            k = (start + slot) % self.number_of_models
            slot += 1

            picked = self._voting_censored_data_selection(
                all_preds=all_preds,
                norm_width=norm_width,
                model_index_to_exclude=k,
                width_norm=width_norm,
            )

            if picked is None:
                # No censored unit currently available for model k.
                consecutive_failures += 1
                continue

            consecutive_failures = 0
            selected_id = picked[0].item()
            selected_per_model[k].append(picked)
            added += 1
            self._log(2, f"[CoTraining]   Model {k}: selected unit {selected_id} ")

            for j in range(self.number_of_models):
                all_preds[j].pop(selected_id, None)
                norm_width[j].pop(selected_id, None)

            remaining_suspension_ids = remaining_suspension_ids[
                remaining_suspension_ids != picked[0]
                ]

        return selected_per_model, remaining_suspension_ids, added

    @staticmethod
    def _concat_selected_units(
            selected: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
            yj: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Concatenate every ``(unit_id, xu, lu, lb)`` newly assigned to a model.

        Args:
            selected: Per-unit ``(unit_id, xu, lu, lb)`` tuples, ``lb`` being the unit's
                per-window survival lower bound.
            yj: The model's current targets, used only to match ``lu``/``lb``'s reshape to
                ``yj``'s layout (``(N,)`` vs ``(N, 1)``).

        Returns:
            ``(new_xu, new_lu, new_is_censored, new_lb)`` -- ``new_is_censored`` is
            ``ones(len(new_xu), dtype=bool)`` (newly-added units are censored by construction);
            ``new_lb`` is built the same way as ``new_lu``.
        """
        new_xu = torch.cat([xu for _, xu, _, _ in selected], dim=0)
        new_lu = torch.cat(
            [lu.view(-1, yj.shape[1]) if yj.dim() > 1 else lu.view(-1) for _, _, lu, _ in selected],
            dim=0,
        )
        new_is_censored = torch.ones(len(new_xu), dtype=torch.bool)
        new_lb = torch.cat(
            [lb.view(-1, yj.shape[1]) if yj.dim() > 1 else lb.view(-1) for _, _, _, lb in selected],
            dim=0,
        )
        return new_xu, new_lu, new_is_censored, new_lb

    @staticmethod
    def _time_gap_sample_weight(time_steps: torch.Tensor) -> np.ndarray:
        """Per-window isotonic ``sample_weight`` proportional to the local time gap ``Delta t``.

        Uses the *central* local gap: for an interior window ``i`` the weight is
        ``(t_{i+1} - t_{i-1}) / 2``; the two endpoints use their one-sided gap. A larger gap means
        the window is more temporally isolated, so it is treated as more independent (weighted up)
        in the pooled-adjacent-violators fit. Non-positive gaps (duplicate/unordered time steps)
        are floored to a small positive value so every window keeps a strictly positive weight.

        Args:
            time_steps: Per-window time steps for a single unit, shape ``(m,)`` or ``(m, 1)``,
                ordered oldest -> newest.

        Returns:
            A ``float64`` array of length ``m`` of strictly positive weights.
        """
        t = time_steps.detach().cpu().reshape(-1).numpy().astype(np.float64)
        m = t.shape[0]
        if m == 1:
            return np.ones(1, dtype=np.float64)
        w = np.empty(m, dtype=np.float64)
        w[0] = t[1] - t[0]
        w[-1] = t[-1] - t[-2]
        if m > 2:
            w[1:-1] = (t[2:] - t[:-2]) / 2.0
        # Guard against non-positive gaps (duplicate/unordered time steps) with a small floor
        # relative to the mean absolute gap so no window collapses to zero weight.
        positive = w[w > 0]
        floor = (positive.mean() * 1e-6) if positive.size > 0 else 1e-6
        return np.maximum(w, floor)

    # ------------------------------------------------------------------ #
    # Training + spec helpers
    # ------------------------------------------------------------------ #

    def _fit_from_scratch(
            self,
            model_index: int,
            x: torch.Tensor,
            y: torch.Tensor,
            val_x: torch.Tensor | None,
            val_y: torch.Tensor | None,
            is_censored: torch.Tensor | None = None,
            lower_bound: torch.Tensor | None = None,
            use_cotraining_survival_loss: bool = False,
    ) -> LightningModule:
        """Train one model from scratch.

        Delegates to :func:`train_module_from_spec`.

        Args:
            model_index: Index of the model being trained.
            x: Training features.
            y: Training targets aligned with ``x``.
            val_x: Optional validation features for early stopping / checkpointing.
            val_y: Optional validation targets.
            is_censored: Optional per-row censoring flag row-aligned with ``x``/``y``, given for
                co-training iterations (censored rows carry a peer-assigned pseudo-label).
            lower_bound: Optional per-row survival lower bound row-aligned with ``x``/``y``.
                See ``is_censored``.
            use_cotraining_survival_loss: When ``True`` (together with ``is_censored``/
                ``lower_bound``), the rebuilt module applies
                ``cotraining_ensemble_survival_loss_function``. Initial training leaves it
                ``False`` (plain MSE).

        Returns:
            The trained ``LightningModule``.
        """
        spec = self._make_fit_spec(
            model_index,
            x,
            y,
            self._cpu_pair(val_x, val_y),
            is_censored=is_censored,
            lower_bound=lower_bound,
            use_cotraining_survival_loss=use_cotraining_survival_loss
        )
        return train_module_from_spec(spec)

    def _make_fit_spec(
            self,
            model_index: int,
            x: torch.Tensor,
            y: torch.Tensor,
            val_cpu: tuple[torch.Tensor | None, torch.Tensor | None],
            is_censored: torch.Tensor | None = None,
            lower_bound: torch.Tensor | None = None,
            use_cotraining_survival_loss: bool = False,
    ) -> TrainingSpec:
        """Build the :class:`TrainingSpec` for a from-scratch training."""
        return TrainingSpec(
            module_builder=self.module_builders[model_index],
            initial_state_dict=self._initial_state_dicts[model_index],
            max_epochs=self.max_epochs[model_index],
            patience=self.patiences[model_index],
            batch_size=self.batchs_size[model_index],
            shuffle=self.shuffle_dataloaders[model_index],
            train_x=x.detach().cpu(),
            train_y=y.detach().cpu(),
            val_x=val_cpu[0],
            val_y=val_cpu[1],
            is_censored=is_censored.detach().cpu() if is_censored is not None else None,
            lower_bound=lower_bound.detach().cpu() if lower_bound is not None else None,
            use_cotraining_survival_loss=use_cotraining_survival_loss,
            cotraining_survival_loss_lambda=self.cotraining_survival_loss_lambda,
        )

    @staticmethod
    def _cpu_pair(
            a: torch.Tensor | None,
            b: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Detach-and-move an optional tensor pair to CPU (for training specs)."""
        a_cpu = a.detach().cpu() if a is not None else None
        b_cpu = b.detach().cpu() if b is not None else None
        return a_cpu, b_cpu

    @staticmethod
    def _sum_durations(durations: list[float | None]) -> float | None:
        """Sum the measured durations, ignoring the ``None`` (not-measured) entries.

        Args:
            durations: Per-model durations in seconds; ``None`` where nothing was measured.

        Returns:
            The sum of the measured entries, or ``None`` when none were measured (so the CSV
            cell stays empty rather than reading a misleading ``0.0``).
        """
        measured = [d for d in durations if d is not None]
        return sum(measured) if measured else None

    def _log_stage_metrics(
            self,
            stage: str,
            h: list[LightningModule],
            models_datasets: list[tuple[torch.Tensor, torch.Tensor]],
            test_data: torch.Tensor,
            test_label: torch.Tensor,
            val_data: torch.Tensor,
            val_label: torch.Tensor,
            score_callback: Callable[[DatasetVersion, torch.Tensor, torch.Tensor], float],
            weight_callback: Callable[[torch.Tensor, torch.Tensor], float],
            weight_mode: str,
            metrics_file: str,
            conformal_times: list[float | None] | None = None,
            train_times: list[float | None] | None = None,
            iteration_time: float | None = None,
    ) -> None:
        """
        Compute and append one row of per-stage metrics to ``metrics_file``.

        For the current models ``h`` this records, per model, the train RMSE (on that
        model's own accumulated ``models_datasets`` split), the validation RMSE and score,
        the test RMSE and the test score; then the averages of the per-model validation and
        test RMSE / score (arithmetic mean, ignoring weights); and finally the validation and
        test RMSE / score of the weighted-ensemble prediction, whose weights are computed on
        the validation set via ``_compute_weights`` (so ``self.weights`` is left untouched).

        The reported score (per model, averaged and weighted) comes from ``score_callback``
        (e.g. the Scania score), while the ensemble weights are derived from
        ``weight_callback`` (e.g. RMSE) — the two are intentionally decoupled so the
        score columns are not just the RMSE used for weighting.

        Note the validation metrics are in-sample with respect to the ensemble weights: the
        same validation set produces the weights, so ``weighted_val_*`` is optimistic and
        only meaningful for tracking a stage-to-stage trend, not as a held-out estimate.

        The last columns are wall-clock durations **in seconds**, measured by the caller:
        ``conformal_time_{j}`` (this stage's ``crepes`` calibration + interval scoring for model
        ``j``), ``conformal_time_total``, ``train_time_{j}`` (this stage's fit of model ``j``),
        ``train_time_total`` and ``iteration_time_total``. Anything the stage did not do is left
        empty (read back as ``NaN`` by ``pandas``): the ``initial`` row has no conformal scoring
        and no iteration time — and no training time at all when the models were reloaded from
        disk instead of trained; the ``final`` row is a pure re-evaluation, so every duration is
        empty; and within an iteration a model that received no censored unit was not trained.

        Args:
            stage: label for the row ("initial", "iteration_<k>" or "final").
            h: the current best model per index.
            models_datasets: per-model ``(x, y)`` accumulated training split.
            test_data, test_label: test set used only for the metrics.
            val_data, val_label: validation set (used for val RMSE and the weights).
            score_callback: score used for the per-model / averaged / weighted test score.
            weight_callback: score used to compute the reported ensemble weights.
            weight_mode: "min"/"max" passed to ``_compute_weights``.
            metrics_file: destination CSV; header written only when it does not yet exist.
            conformal_times: per-model conformal-scoring duration in seconds, ``None`` for a model
                that was not scored. ``None`` (the default) means the whole stage did no conformal
                scoring.
            train_times: per-model training duration in seconds, ``None`` for a model that was not
                trained. ``None`` (the default) means the whole stage trained nothing.
            iteration_time: total duration of the iteration in seconds; ``None`` for the
                ``initial`` / ``final`` stages, which are not iterations.
        """
        test_label_flat = test_label.view(-1).float()
        val_label_flat = val_label.view(-1).float()

        train_rmses: list[float] = []
        val_rmses: list[float] = []
        val_scores: list[float] = []
        val_preds: list[torch.Tensor] = []
        test_rmses: list[float] = []
        test_scores: list[float] = []
        test_preds: list[torch.Tensor] = []

        for j, model in enumerate(h):
            xj, yj = models_datasets[j]
            train_rmses.append(self._mse_on(model, xj, yj) ** 0.5)

            val_pred_j = self._predict(model, val_data).view(-1).to(val_label_flat.device)
            val_preds.append(val_pred_j)
            val_rmses.append((((val_label_flat - val_pred_j) ** 2).mean().item()) ** 0.5)
            val_scores.append(score_callback(self.dataset_version, val_pred_j, val_label_flat))

            pred_j = self._predict(model, test_data).view(-1).to(test_label_flat.device)
            test_preds.append(pred_j)
            test_rmses.append((((test_label_flat - pred_j) ** 2).mean().item()) ** 0.5)
            test_scores.append(score_callback(self.dataset_version, pred_j, test_label_flat))

        n = len(h)
        avg_val_rmse = sum(val_rmses) / n
        avg_val_score = sum(val_scores) / n
        avg_test_rmse = sum(test_rmses) / n
        avg_test_score = sum(test_scores) / n

        # Weights come from the validation set (no test leakage) and do NOT mutate
        # self.weights — they exist only to report the weighted-ensemble metrics.
        # Pass ``h`` explicitly: self.lightning_modules still holds the untrained template
        # modules at this point (they are only replaced by ``h`` when train() finishes),
        # so weighting against it would give weights unrelated to the trained models —
        # and would not match the caller's post-train ``calculate_weights``.
        weights = self._compute_weights(val_data, val_label, weight_callback, weight_mode, models=h)
        weighted_pred = torch.stack(
            [w * pred for w, pred in zip(weights, test_preds)], dim=0
        ).sum(dim=0).view(-1)
        weighted_test_rmse = (((test_label_flat - weighted_pred) ** 2).mean().item()) ** 0.5
        weighted_test_score = score_callback(self.dataset_version, weighted_pred, test_label_flat)

        weighted_val_pred = torch.stack(
            [w * pred for w, pred in zip(weights, val_preds)], dim=0
        ).sum(dim=0).view(-1)
        weighted_val_rmse = (((val_label_flat - weighted_val_pred) ** 2).mean().item()) ** 0.5
        weighted_val_score = score_callback(self.dataset_version, weighted_val_pred, val_label_flat)

        # Durations (seconds). A missing list means "this stage did nothing of that kind"; the
        # totals are the sum of what was actually measured (None when nothing was).
        conformal_times = list(conformal_times) if conformal_times is not None else [None] * n
        train_times = list(train_times) if train_times is not None else [None] * n
        conformal_time_total = self._sum_durations(conformal_times)
        train_time_total = self._sum_durations(train_times)

        header = ["stage"]
        for j in range(n):
            header += [f"train_rmse_{j}", f"val_rmse_{j}", f"val_score_{j}",
                       f"test_rmse_{j}", f"test_score_{j}"]
        header += ["avg_val_rmse", "avg_val_score", "weighted_val_rmse", "weighted_val_score"]
        header += ["avg_test_rmse", "avg_test_score", "weighted_test_rmse", "weighted_test_score"]
        for j in range(n):
            header += [f"weight_{j}"]
        for j in range(n):
            header += [f"conformal_time_{j}"]
        header += ["conformal_time_total"]
        for j in range(n):
            header += [f"train_time_{j}"]
        header += ["train_time_total", "iteration_time_total"]

        row = [stage]
        for j in range(n):
            row += [train_rmses[j], val_rmses[j], val_scores[j], test_rmses[j], test_scores[j]]
        row += [avg_val_rmse, avg_val_score, weighted_val_rmse, weighted_val_score]
        row += [avg_test_rmse, avg_test_score, weighted_test_rmse, weighted_test_score]
        for j in range(n):
            row += [weights[j]]
        row += conformal_times
        row += [conformal_time_total]
        row += train_times
        row += [train_time_total, iteration_time]

        # Append per call (crash-safe, no file-handle lifecycle), writing the header only
        # the first time the file is created — mirrors the append style of ``_log``.
        write_header = not os.path.exists(metrics_file)
        with open(metrics_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(header)
            writer.writerow(row)

        self._log(1, f"[CoTraining] Metrics [{stage}] | "
                     f"avg val RMSE: {avg_val_rmse:.4f} | avg val score: {avg_val_score:.4f} | "
                     f"weighted val RMSE: {weighted_val_rmse:.4f} | "
                     f"weighted val score: {weighted_val_score:.4f} | "
                     f"avg test RMSE: {avg_test_rmse:.4f} | avg test score: {avg_test_score:.4f} | "
                     f"weighted test RMSE: {weighted_test_rmse:.4f} | "
                     f"weighted test score: {weighted_test_score:.4f}")

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Ensemble prediction: L^P = w1*h1(x) + w2*h2(x) + ...

        :param x: Shape (N, *feature_dims) for multiple samples, or (*feature_dims,) for a single sample.

        :return Tensor of shape (N, *output_dims) for multiple samples, or (*output_dims,) for a single sample.
        """
        if self.weights is None:
            raise ValueError(
                "Weights are not provided. Provide them when instanciate the class or train the ensemble first.")

        single_sample = x.dim() == 1
        if single_sample:
            x = x.unsqueeze(0)

        weighted_preds = []
        for j, model in enumerate(self.lightning_modules):
            pred = self._predict(model, x)  # shape (N, *output_dims)
            weighted_preds.append(pred * self.weights[j])

        result = torch.stack(weighted_preds, dim=0).sum(dim=0)  # shape (N, *output_dims)

        if single_sample:
            result = result.squeeze(0)

        return result

    def predict_per_model(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        Per-model (unweighted) predictions, one tensor per model in the ensemble.

        Unlike :meth:`predict`, no weighting is applied — this is used to report each model's
        own test metrics (e.g. the per-model test RMSE columns of the summary CSV).

        :param x: torch.Tensor
            Input features of shape ``(N, *feature_dims)``.
        :return: list[torch.Tensor]
            One prediction tensor per model, each of shape ``(N, *output_dims)``.
        """
        return [self._predict(model, x) for model in self.lightning_modules]

    def _flatten(self, x: torch.Tensor) -> np.ndarray:
        """Flatten ``(N, seq_len, n_features)`` features to a 2-D ``(N, seq_len*n_features)``
        float32 numpy array, as required by ``crepes`` and its kNN ``DifficultyEstimator``."""
        return x.reshape(x.shape[0], -1).detach().cpu().numpy().astype(np.float32)

    def _build_calibrated_regressor(
            self,
            model: LightningModule,
            train_x: torch.Tensor,
            train_y: torch.Tensor,
            calib_x: torch.Tensor,
            calib_y: torch.Tensor,
    ) -> WrapRegressor:
        """
        Wrap an already-trained ``model`` in a normalized (and optionally Mondrian / CPS)
        conformal regressor.

        A ``DifficultyEstimator`` is always fitted on the model's (flattened) training
        features so the conformal intervals are *normalized* — their width varies per instance
        with how far the instance is from the training data. Without it a standard conformal
        regressor would return the same width for every unit, giving nothing to rank on. When
        ``self.use_mondrian_categorizer`` is set, a ``MondrianCategorizer`` (fit on the same
        difficulty scores) additionally bins calibration instances into
        ``self.mondrian_no_bins`` categories. The regressor (or, when ``self.use_cps`` is set,
        predictive system) is calibrated on the validation set. crepes never calls ``.fit`` on
        the learner, so wrapping the pre-trained model via ``_TorchRegressorAdapter`` is
        sufficient.
        """
        seq_len, n_features = train_x.shape[1], train_x.shape[2]

        # Bound the transient (n_query x n_train) distance buffer sklearn allocates inside the
        # kNN DifficultyEstimator (used by crepes for calibrate / predict_int). The default
        # working_memory (1024 MB) can spike host RAM well past a small budget; 128 MB only
        # changes the internal chunk size, not the numerical result.
        sklearn.set_config(working_memory=128)

        adapter = _TorchRegressorAdapter(self._predict, model, seq_len, n_features)

        residuals = train_y.view(-1).cpu().numpy().astype(np.float32) - adapter.predict(self._flatten(train_x))

        de = DifficultyEstimator()
        de.fit(
            X=self._flatten(train_x),
            residuals=residuals,
            k=self.difficulty_estimator_k,
        )

        mc = None
        if self.use_mondrian_categorizer:
            mc = MondrianCategorizer()
            mc.fit(X=self._flatten(train_x), de=de, no_bins=self.mondrian_no_bins)

        wrapper = WrapRegressor(adapter)
        wrapper.calibrate(
            X=self._flatten(calib_x),
            y=calib_y.view(-1).detach().cpu().numpy().astype(np.float32),
            de=de,
            mc=mc,
            cps=self.use_cps,
        )
        return wrapper

    def _mse_on(self, model: LightningModule, x: torch.Tensor, y: torch.Tensor) -> float:
        """Mean squared error of ``model`` on ``(x, y)``, used for the per-stage metrics."""
        y_flat = y.view(-1)
        pred_flat = self._predict(model, x).view(-1)
        return ((y_flat - pred_flat) ** 2).mean().item()

    def _predict(
            self,
            model: LightningModule,
            x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict the output for the given model index and input data.

        :param model: LightningModule
            The lightning module to use for prediction.
        :param x: torch.Tensor
            The input data features.
        :return: torch.Tensor
            The predicted output.
        """
        model.eval()
        device = next(model.parameters()).device

        with torch.no_grad():
            if self._inference_batch_size is None:
                return model(x.to(device))

            # Chunk the forward pass so peak activation memory is O(batch) rather than
            # O(len(x)). Each chunk's output is moved back to the input's device before
            # concatenation so the result matches the single-shot path exactly.
            outputs = []
            for start in range(0, len(x), self._inference_batch_size):
                chunk = x[start:start + self._inference_batch_size].to(device)
                outputs.append(model(chunk).to(x.device))
            return torch.cat(outputs, dim=0)

    def _normalized_widths(
            self,
            all_preds: dict[int, OrderedDict],
    ) -> dict[int, dict[int, float]]:
        r"""Normalize each model's interval widths by that model's median width.

        Each model calibrates its own conformal regressor, so raw widths live on different
        scales and cannot be compared across models directly. Dividing every model's widths by
        that model's median over the remaining units puts them on a common, model-relative scale
        (a normalized width of ~1.0 is a typical width for that model, ``< 1`` more confident than
        typical). This normalized width drives both the consensus average and the most-confident
        peer selection in ``_voting_censored_data_selection``.

        Args:
            all_preds: mapping from model index j to an OrderedDict of
                ``{unit_id_int: (unit_id, xu, lu_p, lower, upper, width, residual, raw_lu_p)}`` (index 5 = raw width).

        Returns:
            ``{model_index: {unit_id_int: normalized_width}}``. If a model's widths are degenerate
            (median ``<= 0``, e.g. all zero), every unit gets a normalized width of ``1.0`` so the
            ranking simply has nothing to discriminate on rather than dividing by zero.
        """
        norm: dict[int, dict[int, float]] = {}
        for j, preds in all_preds.items():
            widths = [tup[5] for tup in preds.values()]
            if not widths:
                norm[j] = {}
                continue
            median = float(np.median(widths))
            if median <= 0:
                norm[j] = {uid: 1.0 for uid in preds}
            else:
                norm[j] = {uid: tup[5] / median for uid, tup in preds.items()}
        return norm

    def _log_confidence_ranking(
            self,
            selection_scores: dict[int, dict[int, float]],
    ) -> None:
        r"""Log, one line per model, every pooled censored unit sorted from most to least confident.

        This makes it easy to eyeball whether the models agree on which units are confident
        (they rank the same unit ids first) or disagree. The score shown is the per-model
        selection score (:meth:`_selection_scores`): the median-normalized conformal interval
        width, blended with the normalized projection residual, so scores are on a comparable, model-relative scale. Smaller = more confident, so
        units are listed in ascending score order (most confident first).

        Format per model::

            [CoTraining]   Model j confidence ranking (most confident first): [uid: score, uid: score, ...]

        Args:
            selection_scores: mapping from model index j to ``{unit_id_int: selection_score}``
                (the output of :meth:`_selection_scores`).
        """
        self._log(1, "[CoTraining]   Confidence ranking per model (unit_id: selection_score, "
                     "smaller = more confident):")
        for j in range(self.number_of_models):
            scores_j = selection_scores.get(j, {})
            ranked = sorted(scores_j.items(), key=lambda kv: kv[1])
            formatted = ", ".join(f"{uid}: {score:.4f}" for uid, score in ranked)
            self._log(2, f"[CoTraining]   Model {j} confidence ranking (most confident first): "
                         f"[{formatted}]")

    def _selection_scores(
            self,
            all_preds: dict[int, OrderedDict],
            width_norm: dict[int, dict[int, float]] | None = None,
    ) -> dict[int, dict[int, float]]:
        r"""Per-model, per-unit score used to rank censored units (smaller = better).

        The base score is the median-normalized conformal interval width
        (:meth:`_normalized_widths`). When ``monotone_residual_weight`` is non-zero, the
        normalized projection residual is blended in:

            ``score = width_norm + monotone_residual_weight * residual_norm``

        so a unit is preferred only when a model is both *narrow* (a confident interval) and
        *physically self-consistent* (a small residual — its raw predictions barely had to move
        to become monotone / above the survival bound). With the weight 0 this returns exactly
        :meth:`_normalized_widths`.

        Each model's residuals are normalized by that model's own **mean** (not the median used
        for widths). Residuals are a mostly-zero-with-spikes quantity: censored pools often have
        >= half their units at residual 0 (single-window or already-valid units), so a median
        would be 0 and — with the zero fallback below — the residual term would be silently
        dropped exactly when some units *do* violate. The mean is > 0 whenever *any* unit has a
        violation, so the residual signal is applied consistently. The fallback when the mean is
        ``<= 0`` (all residuals zero) is **0.0**, not the ``1.0`` used for widths: with no
        violations the residual term must contribute nothing rather than a phantom typical value.

        Args:
            all_preds: mapping from model index j to an OrderedDict of
                ``{unit_id_int: (uid, xu, lu_p, lower, upper, width, residual)}``.

        Returns:
            ``{model_index: {unit_id_int: score}}``.
        """
        if width_norm is None:
            width_norm = self._normalized_widths(all_preds)
        if self.monotone_residual_weight == 0:
            return width_norm

        scores: dict[int, dict[int, float]] = {}
        for j, preds in all_preds.items():
            scores[j] = {}
            if not preds:
                continue
            residual_values = [tup[6] for tup in preds.values()]
            mean = float(np.mean(residual_values))
            for uid, tup in preds.items():
                res_norm = tup[6] / mean if mean > 0 else 0.0
                scores[j][uid] = width_norm[j][uid] + self.monotone_residual_weight * res_norm
        return scores

    def _voting_censored_data_selection(
            self,
            all_preds: dict[int, OrderedDict],
            norm_width: dict[int, dict[int, float]],
            model_index_to_exclude: int,
            width_norm: dict[int, dict[int, float]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        r"""Select the censored unit the *other* models are most confident about.

        For each candidate unit u, the average **normalized** interval width (see
        ``_normalized_widths``) is computed over all models j ≠ k. Normalizing first matters
        because each model calibrates its own conformal regressor independently, so raw widths
        aren't on a comparable scale — a systematically noisier model would otherwise dominate
        the average regardless of which unit is actually easiest for it. The unit with the
        *smallest* average normalized width (i.e. the tightest, most confident consensus among
        the other models) is selected.

        The pseudo-label assigned to model k comes from its peers j ≠ k (model k's own
        predictions are ignored so it genuinely learns from its peers — the co-training
        principle): it is the single peer with the smallest *normalized* score for that unit
        (the most confident peer).

        A peer's prediction can never be used as the pseudo-label source if it is physically
        impossible: a censored unit's true RUL cannot be less than the time already observed
        without failure (its survival lower bound). Peers whose monotone-projected
        label falls below that bound at any window are excluded from the pseudo-label source
        (``valid_contributors`` below); if *every* peer is excluded this way, the unit is not
        added to model k's dataset this round at all (``None`` is returned, and this is
        logged).

        Args:
            all_preds: mapping from model index j to an OrderedDict of
                ``{unit_id_int: (unit_id_tensor, xu, lu_p, lower, upper, width, residual, raw_lu_p, lb)}``
                (``lb`` is the unit's per-window survival lower bound).
            norm_width: mapping from model index j to ``{unit_id_int: score}`` (the blended
                selection score from ``_selection_scores``).
            model_index_to_exclude: index k of the model being updated — its own
                predictions are excluded from both the width average and the pseudo-label.
            width_norm: pure normalized widths (before the residual blend), for logging only.

        Returns:
            ``(unit_id, xu, lu_p, lb)`` for the selected unit (``lb`` is the unit's per-window
            survival lower bound), or ``None`` if no unit is available (including when every
            peer's prediction is physically invalid).
        """
        # Collect every unit_id that at least one non-excluded model has scored.
        all_unit_ids: set[int] = {
            uid
            for j, preds in all_preds.items()
            if j != model_index_to_exclude
            for uid in preds
        }

        best_avg_width: float | None = None
        best_unit_id_int: int | None = None

        for unit_id_int in all_unit_ids:
            widths = [
                norm_width[j][unit_id_int]
                for j in all_preds
                if j != model_index_to_exclude and unit_id_int in all_preds[j]
            ]
            if not widths:
                continue
            avg_width = sum(widths) / len(widths)
            if best_avg_width is None or avg_width < best_avg_width:
                best_avg_width = avg_width
                best_unit_id_int = unit_id_int

        if best_unit_id_int is None:
            return None

        # The peers j ≠ k that scored this unit contribute the pseudo-label.
        contributors = [
            j for j in all_preds
            if j != model_index_to_exclude and best_unit_id_int in all_preds[j]
        ]

        def _label_is_valid(j: int) -> bool:
            """A peer's projected label is valid iff no window falls below the unit's survival
            lower bound (impossible: RUL can't be less than the time already observed without
            failure)."""
            entry = all_preds[j][best_unit_id_int]
            lb = entry[8]
            return bool((entry[2].view(-1) >= lb.view(-1)).all())

        # Peers whose prediction is physically valid are the only ones eligible to be the
        # pseudo-label source; the unit-selection above (best_unit_id_int / best_avg_width)
        # is unaffected by this filter.
        valid_contributors = [j for j in contributors if _label_is_valid(j)]

        if not valid_contributors:
            self._log(2, f"[CoTraining]     Unit {best_unit_id_int} NOT added for model "
                         f"{model_index_to_exclude}: every peer model predicted a RUL below "
                         f"the survival lower bound (physically impossible).")
            return None

        most_confident_j = min(valid_contributors, key=lambda j: norm_width[j][best_unit_id_int])

        unit_id, xu, lu_p, _, _, _, _, _, lb = all_preds[most_confident_j][best_unit_id_int]

        self._log(2, f"[CoTraining]     Unit {best_unit_id_int} selected for model {model_index_to_exclude} | "
                     f"best avg normalized width = {best_avg_width:.4f}")

        num_sequences = lu_p.view(-1).shape[0]

        # Effectiveness tracking for the monotone-projection score. ``norm_width`` here is the
        # *blended* score (width_norm + lambda*residual_norm); ``width_norm`` is the pure width
        # term, computed once over the full pool and passed in (recomputing here would use the
        # already-popped ``all_preds`` and shift the medians, so "before"/"after" must not be
        # derived from the shrunk map).
        self._log(2, f"[CoTraining]     Unit {best_unit_id_int} normalized width before -> after "
                     f"residual blend (residual) per peer model:")
        for j in contributors:
            self._log(2, f"[CoTraining]     \tmodel {j}: {width_norm[j][best_unit_id_int]:.4f} -> "
                         f"{norm_width[j][best_unit_id_int]:.4f} "
                         f"(residual {all_preds[j][best_unit_id_int][6]:.4f})")

        self._log(2, f"[CoTraining]     Unit {best_unit_id_int} RUL before / after monotone projection "
                     f"per peer model ({num_sequences} sequences for this unit):")
        for j in contributors:
            raw_list = [round(v, 4) for v in all_preds[j][best_unit_id_int][7].view(-1).tolist()]
            proj_list = [round(v, 4) for v in all_preds[j][best_unit_id_int][2].view(-1).tolist()]
            self._log(2, f"[CoTraining]     \tmodel {j} before: {raw_list}")
            self._log(2, f"[CoTraining]     \tmodel {j} after : {proj_list}")
            lb_j = all_preds[j][best_unit_id_int][8]
            if not bool((all_preds[j][best_unit_id_int][7].view(-1) >= lb_j.view(-1)).all()):
                self._log(2, f"[CoTraining]     \tmodel {j} predicted a wrong RUL for unit "
                             f"{best_unit_id_int} (raw prediction below survival lower bound "
                             f"{[round(v, 4) for v in lb_j.view(-1).tolist()]}).")

        self._log(2, f"[CoTraining]     Unit {best_unit_id_int} chosen RUL ({num_sequences} sequences for this "
                     f"unit, from most confident valid peer, model {most_confident_j}): "
                     f"{[round(v, 4) for v in lu_p.view(-1).tolist()]}")

        return unit_id, xu, lu_p, lb

    def _check_if_training_is_possible(self):
        if not self._configured:
            raise ValueError("You need to call setup_training_builder before calling train.")

    def calculate_weights(
            self,
            x_test: torch.Tensor,
            target: torch.Tensor,
            criteria_callback: Callable[[torch.Tensor, torch.Tensor], float],
            mode: str,
    ):
        """
        Args:
            x_test: validation features to score the models on.
            target: validation labels.
            criteria_callback: per-model score callback (e.g. RMSE).
            mode: "min" or "max", passed to ``_compute_weights``.
        """
        self.weights = self._compute_weights(x_test, target, criteria_callback, mode)

        self._log(1, f"[CoTraining] Weights assigned: "
                     f"{[f'model {j}={round(w, 4)}' for j, w in enumerate(self.weights)]}")

    def _compute_weights(
            self,
            x_test: torch.Tensor,
            target: torch.Tensor,
            criteria_callback: Callable[[torch.Tensor, torch.Tensor], float],
            mode: str,
            models: list[LightningModule] | None = None,
    ) -> list[float]:
        """
        Compute the ensemble weights for the current models and return them **without**
        mutating ``self.weights``.

        This holds the scoring→weight math shared by ``calculate_weights`` (which stores
        the result) and the per-stage metrics logging in ``train`` (which needs weights
        for the "with weights" test metrics without changing the ensemble's state).

        Args:
            x_test: features to score the models on (the validation set is used at the
                call sites, to avoid leaking test information into the weighting).
            target: labels associated with ``x_test``.
            criteria_callback: per-model score, lower-is-better for ``mode="min"``.
            mode: "min" (lower score is better → inverse weighting) or "max".
            models: the models to weight. Defaults to ``self.lightning_modules``. During
                ``train`` the trained models live in a local list (``h``) and are only
                assigned to ``self.lightning_modules`` at the very end, so the per-stage
                metrics must pass that list explicitly — otherwise the weights would be
                derived from the still-untrained template modules.

        Returns:
            list[float]: one normalized weight per model, summing to 1.
        """
        if mode not in ["min", "max"]:
            raise ValueError("Mode must be either 'min' or 'max'.")

        if models is None:
            models = self.lightning_modules

        scores = []

        # Flatten both sides so the criteria callback compares aligned (N,) vectors
        # instead of broadcasting (N, 1) against (N,) into an (N, N) matrix.
        target_flat = target.view(-1).float()

        for model in models:
            pred = self._predict(model, x_test).view(-1).to(target_flat.device)
            scores.append(criteria_callback(pred, target_flat))

        self._log(1, f"[CoTraining] Calculating weights (mode={mode}) | "
                     f"scores per model: {[round(s, 4) for s in scores]}")

        if mode == "min":
            if any(s == 0 for s in scores):
                raise ValueError(
                    "At least one model has a score of zero in 'min' mode, inverse weighting is undefined.")
            inv_scores = [1.0 / s for s in scores]
            total = sum(inv_scores)
            return [inv_s / total for inv_s in inv_scores]

        total = sum(scores)
        if total == 0:
            raise ValueError(f"The sum of scores from all models is zero, cannot calculate weights : {scores}")
        return [s / total for s in scores]

    @staticmethod
    def _monotone_project(
            preds: torch.Tensor,
            lower_bounds: torch.Tensor | None = None,
            sample_weight: "np.ndarray | torch.Tensor | None" = None,
    ) -> tuple[torch.Tensor, float]:
        """Project a censored unit's per-window RUL predictions onto the closest valid sequence.

        A censored unit's windows are ordered oldest -> newest, so its true RUL must be
        **non-increasing** along that axis. The raw per-window predictions (independent forward
        passes) are noisy and need not respect that, so they are projected onto the closest
        non-increasing sequence via isotonic regression (``increasing=False``). When
        ``lower_bounds`` is given (the per-window survival lower bound of a censored unit, itself
        non-increasing), the projection is additionally clipped up to it — the ``max`` of two
        non-increasing sequences stays non-increasing, so monotonicity is preserved and the clip
        distance is folded into the residual.

        The **residual** (mean absolute deviation between the raw and projected sequence) measures
        how far the model's predictions had to move to become physically valid: a small residual
        means the model was already self-consistent on that unit (a strong trust signal), a large
        one means it was incoherent.

        :param preds: Raw per-window predictions, shape ``(m,)`` or ``(m, 1)``.
        :param lower_bounds: Optional per-window lower bounds, broadcastable to ``(m,)``; projected
            values below their bound are raised to it. ``None`` skips the censoring clip.
        :param sample_weight: Optional per-window weights (length ``m``) forwarded to
            ``IsotonicRegression.fit_transform``. Windows with a larger weight contribute more to the
            pooled-adjacent-violators fit, so temporally isolated windows (large local time gap) can
            be weighted up. ``None`` (default) is the unweighted fit and is byte-for-byte identical to
            the legacy behavior.
        :return: ``(projected, residual)`` where ``projected`` has the same shape/dtype as
            ``preds`` and ``residual`` is ``mean(|raw - projected|)`` (``0.0`` when nothing moved).
        """
        r = preds.detach().cpu().reshape(-1).numpy().astype(np.float64)
        m = r.shape[0]

        sw = None
        if sample_weight is not None:
            sw = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
            if sw.shape[0] != m:
                raise ValueError(
                    f"sample_weight length ({sw.shape[0]}) must match the number of windows ({m}).")

        # A single window is trivially "monotone" (nothing to order), but a lower-bound clip can
        # still apply, so only the isotonic step is skipped for m == 1.
        if m == 1:
            proj = r.copy()
        else:
            proj = IsotonicRegression(increasing=False, out_of_bounds="clip").fit_transform(
                np.arange(m), r, sample_weight=sw)

        if lower_bounds is not None:
            lb = lower_bounds.detach().cpu().reshape(-1).numpy().astype(np.float64)
            proj = np.maximum(proj, lb)

        residual = float(np.mean(np.abs(r - proj)))
        projected = torch.from_numpy(proj).to(dtype=preds.dtype).reshape(preds.shape)
        return projected, residual

    @staticmethod
    def _mondrian_calibration_diagnostic(
            mc,
            de,
            train_x,
            calib_x,
            confidence,
            use_cps,
            no_bins
    ):
        """Describe finite-interval support without changing the active categorizer or RNG."""

        def supported(n):
            if use_cps:
                low = (1 - confidence) / 2
                high = confidence + (1 - confidence) / 2
                return int(low * (n + 1)) - 1 >= 0 and int(np.ceil(high * (n + 1))) - 1 < n
            return int((1 - confidence) * (n + 1)) - 1 >= 0

        minimum = max(1, int(np.ceil((2 if use_cps else 1) / (1 - confidence))) - 1)
        while not supported(minimum):
            minimum += 1
        while minimum > 1 and supported(minimum - 1):
            minimum -= 1

        def counts_for(categorizer):
            labels = categorizer.apply(calib_x)
            return {b: int(np.sum(labels == b))
                    for b in range(len(categorizer.bin_thresholds) - 1)}

        state = np.random.get_state()
        try:
            counts = counts_for(mc)
            deficient = {b: n for b, n in counts.items() if not supported(n)}
            message = (f"{'INSUFFICIENT' if deficient else 'OK'} | confidence={confidence} "
                       f"cps={use_cps} bins={no_bins} | calibration windows={len(calib_x)} "
                       f"required per bin={minimum} | counts={counts}")
            if deficient:
                message += f" | deficient bins (count, deficit)={ {b: (n, minimum - n) for b, n in deficient.items()} }"
                recommendation = None
                for bins in range(no_bins - 1, 1, -1):
                    trial = MondrianCategorizer()
                    trial.fit(X=train_x, de=de, no_bins=bins)
                    if all(supported(n) for n in counts_for(trial).values()):
                        recommendation = bins
                        break
                message += (f" | largest verified smaller bin count={recommendation}"
                            if recommendation is not None else
                            " | no supported smaller Mondrian bin count >=2 found")
                message += f" | theoretical minimum total={no_bins * minimum} windows (necessary, not sufficient)"
                smallest = min(counts.values(), default=0)
                if smallest:
                    estimate = int(np.ceil(len(calib_x) * minimum / smallest))
                    message += (f" | estimated calibration size={estimate} windows "
                                f"(+{estimate - len(calib_x)} versus current {len(calib_x)}), "
                                "assuming unchanged bin proportions")
                else:
                    message += " | calibration-size estimate unavailable: an empty bin has no observed proportion"
                message += " | guidance applies only to this model and iteration; settings unchanged"
            return message
        finally:
            np.random.set_state(state)


