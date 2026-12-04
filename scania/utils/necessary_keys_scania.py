# =======================================================
# DATASET
# =======================================================
from shared.utils.necessary_shared_keys import (
    SEQUENCE_LEN,
    SEED,
    VALIDATION_RATE,
    NORM_TYPE,
    RETURN_SEQUENCE_LABEL,
    BATCH_SIZE,
    CALIB_RATE
)

DATA_FRACTION="data_fraction"
TEST_RATE="test_rate"
STRATIFY="stratify"
NUM_WORKERS="num_workers"
PIN_MEMORY="pin_memory"
SHUFFLE_LOADER="shuffle_loader"
COUNTER_MODE="counter_mode"
INCLUDE_HISTOGRAMS="include_histograms"
HISTOGRAM_MODE="histogram_mode"

COMMON_NECESSARY_DATASET_KEYS = [
    SEQUENCE_LEN,
    SEED,
    DATA_FRACTION,
    VALIDATION_RATE,
    TEST_RATE,
    STRATIFY,
    NORM_TYPE,
    NUM_WORKERS,
    PIN_MEMORY,
    RETURN_SEQUENCE_LABEL,
    BATCH_SIZE,
    SHUFFLE_LOADER,
    COUNTER_MODE,
    INCLUDE_HISTOGRAMS,
    HISTOGRAM_MODE,
]

CONFORMAL_CO_TRAINING_ENSEMBLE_NECESSARY_DATASET_KEYS = COMMON_NECESSARY_DATASET_KEYS + [CALIB_RATE]


