from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler


class SequenceScalers:
    def __init__(self) -> None:
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()

    def fit(self, features: np.ndarray, target: np.ndarray) -> None:
        self.feature_scaler.fit(features)
        self.target_scaler.fit(target.reshape(-1, 1))

    def transform_features(self, features: np.ndarray) -> np.ndarray:
        return self.feature_scaler.transform(features)

    def transform_target(self, target: np.ndarray) -> np.ndarray:
        return self.target_scaler.transform(target.reshape(-1, 1)).reshape(-1)

    def inverse_target(self, target: np.ndarray) -> np.ndarray:
        original_shape = target.shape
        return self.target_scaler.inverse_transform(target.reshape(-1, 1)).reshape(original_shape)

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.feature_scaler, output_dir / "feature_scaler.pkl")
        joblib.dump(self.target_scaler, output_dir / "target_scaler.pkl")

    @classmethod
    def load(cls, input_dir: Path) -> "SequenceScalers":
        scalers = cls()
        scalers.feature_scaler = joblib.load(input_dir / "feature_scaler.pkl")
        scalers.target_scaler = joblib.load(input_dir / "target_scaler.pkl")
        return scalers

