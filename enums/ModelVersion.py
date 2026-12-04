from enum import Enum


class ModelVersion(Enum):
    LSTM = "lstm"
    TRANSFORMER_FEATURES = "transformer_features"
    CNN = "cnn"
    CONFORMAL_COTRAINING_ENSEMBLE = "conformal_cotraining_ensemble"
