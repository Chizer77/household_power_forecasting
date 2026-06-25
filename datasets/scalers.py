from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler


class SequenceScalers:
    def __init__(self) -> None:
        self.feature_scaler = StandardScaler()
        self.residual_scaler = StandardScaler()
        self.wavelet_scaler = StandardScaler()
        self.has_wavelet_scaler = False

    def fit(self, features: np.ndarray) -> None:
        self.feature_scaler.fit(features)

    def fit_residuals(self, residuals: np.ndarray) -> None:
        self.residual_scaler.fit(residuals.reshape(-1, 1))

    def fit_wavelets(self, wavelets: np.ndarray) -> None:
        self.wavelet_scaler.fit(wavelets.reshape(-1, wavelets.shape[-1]))
        self.has_wavelet_scaler = True

    def transform_features(self, features: np.ndarray) -> np.ndarray:
        return self.feature_scaler.transform(features)

    def inverse_feature_column(self, values: np.ndarray, column_index: int) -> np.ndarray:
        return values * self.feature_scaler.scale_[column_index] + self.feature_scaler.mean_[column_index]

    def transform_residuals(self, residuals: np.ndarray) -> np.ndarray:
        original_shape = residuals.shape
        return self.residual_scaler.transform(residuals.reshape(-1, 1)).reshape(original_shape)

    def transform_wavelets(self, wavelets: np.ndarray) -> np.ndarray:
        if not self.has_wavelet_scaler:
            raise ValueError("Wavelet scaler has not been fitted.")
        original_shape = wavelets.shape
        return self.wavelet_scaler.transform(wavelets.reshape(-1, original_shape[-1])).reshape(original_shape)

    def inverse_residuals(self, residuals: np.ndarray) -> np.ndarray:
        original_shape = residuals.shape
        return self.residual_scaler.inverse_transform(residuals.reshape(-1, 1)).reshape(original_shape)

    def save(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.feature_scaler, output_dir / "feature_scaler.pkl")
        joblib.dump(self.residual_scaler, output_dir / "residual_scaler.pkl")
        if self.has_wavelet_scaler:
            joblib.dump(self.wavelet_scaler, output_dir / "wavelet_scaler.pkl")

    @classmethod
    def load(cls, input_dir: Path) -> "SequenceScalers":
        scalers = cls()
        scalers.feature_scaler = joblib.load(input_dir / "feature_scaler.pkl")
        scalers.residual_scaler = joblib.load(input_dir / "residual_scaler.pkl")
        wavelet_scaler_path = input_dir / "wavelet_scaler.pkl"
        if wavelet_scaler_path.exists():
            scalers.wavelet_scaler = joblib.load(wavelet_scaler_path)
            scalers.has_wavelet_scaler = True
        return scalers
