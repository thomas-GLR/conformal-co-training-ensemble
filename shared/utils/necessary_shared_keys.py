# =======================================================
# DATASET KEYS
# =======================================================

SEQUENCE_LEN="sequence_len"
SEED="seed"
VALIDATION_RATE="val_rate"
NORM_TYPE="norm_type"
RETURN_SEQUENCE_LABEL="return_sequence_label"
BATCH_SIZE="batch_size"

CALIB_RATE="calib_rate"

MODELS="models"

NECESSARY_CONFORMAL_CO_TRAINING_ENSEMBLE_KEYS = [
    MODELS,
]

# =======================================================
# MODELS PARAMS
# =======================================================

NECESSARY_CNN_KEYS = []

NECESSARY_LSTM_KEYS = [
    "hidden_dim",
    "lstm_num_layers",
    "lstm_dropout",
    "fc_layer_dim",
    "fc_dropout",
]

NECESSARY_TRANSFORMER_FEATURES_KEYS = [
    "transformer_encoder_head_num",
    "transformer_num_layer",
    "fc_layer_dim",
    "fc_dropout",
]

# The co-training ensembles take a variable-length list of models; per-model architecture
# params + per-model lr/max_epochs/patience/rul_target_standardization live inside each list
# entry (validated in scania.utils.utils_cotraining_common.parse_models_config), so only the
# list itself is required at the config-block level.
NECESSARY_CO_TRAINING_ENSEMBLE_KEYS = [
    MODELS,
]

# =======================================================
# TRAINING PARAMS
# =======================================================

# CONFORMAL_CO_TRAINING_ENSEMBLE
ITERATIONS="iterations"
SUSPENSION_POOL_SIZE="suspension_pool_size"
ADD_RATIO="add_ratio"
CONFIDENCE="confidence"
INFERENCE_BATCH_SIZE="inference_batch_size"
CONFIDENCE_WIDTH_THRESHOLD="confidence_width_threshold"
MONOTONE_RESIDUAL_WEIGHT="monotone_residual_weight"
COTRAINING_SURVIVAL_LOSS_LAMBDA="cotraining_survival_loss_lambda"
USE_MONDRIAN_CATEGORIZER="use_mondrian_categorizer"
MONDRIAN_NO_BINS="mondrian_no_bins"
USE_CPS="use_cps"
DIFFICULTY_ESTIMATOR_K="difficulty_estimator_k"

# BACKBONE MODELS
LEARNING_RATE="lr"
MAX_EPOCHS="max_epochs"
PATIENCE= "patience"
WEIGHT_DECAY="weight_decay"
RUL_TARGET_STANDARDIZATION="rul_target_standardization"

NECESSARY_TRAINING_BACKBONE_MODEL_KEYS = [
    LEARNING_RATE,
    MAX_EPOCHS,
    PATIENCE,
    WEIGHT_DECAY,
    RUL_TARGET_STANDARDIZATION,
]

NECESSARY_TRAINING_CONFORMAL_CO_TRAINING_ENSEMBLE_KEYS = [
    ITERATIONS,
    SUSPENSION_POOL_SIZE,
    ADD_RATIO,
    CONFIDENCE,
    # Chunk size for inference forward passes; caps peak memory during conformal scoring/metrics.
    INFERENCE_BATCH_SIZE,
    CONFIDENCE_WIDTH_THRESHOLD,
    MONOTONE_RESIDUAL_WEIGHT,
    COTRAINING_SURVIVAL_LOSS_LAMBDA,
    USE_MONDRIAN_CATEGORIZER,
    MONDRIAN_NO_BINS,
    USE_CPS,
    DIFFICULTY_ESTIMATOR_K,
]
