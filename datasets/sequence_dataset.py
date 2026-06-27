from pathlib import Path

import numpy as np
import pandas as pd

from datasets.scalers import SequenceScalers


FUTURE_FEATURE_COLUMNS = [
    "is_weekend",
    "sin_day_of_year",
    "cos_day_of_year",
    "sin_month",
    "cos_month",
]

DAY_OF_YEAR_INDEX_SIZE = 367


class PowerSequenceDataset:
    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        future_features: np.ndarray,
        wavelet_features: np.ndarray | None = None,
        seasonal_features: np.ndarray | None = None,
    ) -> None:
        self.features = features.astype(np.float32)
        self.targets = targets.astype(np.float32)
        self.future_features = future_features.astype(np.float32)
        self.wavelet_features = None if wavelet_features is None else wavelet_features.astype(np.float32)
        self.seasonal_features = None if seasonal_features is None else seasonal_features.astype(np.float32)
        if self.wavelet_features is not None and self.seasonal_features is None:
            raise ValueError("Improved windows must include seasonal features. Rebuild windows with --rebuild-windows.")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        if self.wavelet_features is not None and self.seasonal_features is not None:
            return (
                self.features[index],
                self.targets[index],
                self.future_features[index],
                self.wavelet_features[index],
                self.seasonal_features[index],
            )
        return self.features[index], self.targets[index], self.future_features[index]


def prepare_sequence_data(config: dict, project_dir: Path) -> dict:
    data_path = project_dir / config["data_path"]
    window_dir = project_dir / config["window_dir"]
    frame = pd.read_csv(data_path, parse_dates=["date"]).sort_values("date")

    feature_columns = config["feature_columns"]
    target_column = config["target_column"]
    _validate_columns(frame, [*feature_columns, target_column, *FUTURE_FEATURE_COLUMNS])

    features = frame[feature_columns].to_numpy(dtype=np.float64)
    future_features = frame[FUTURE_FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    day_of_year_values = frame["date"].dt.dayofyear.to_numpy(dtype=np.int64)
    target = frame[target_column].to_numpy(dtype=np.float64)

    input_len = config["input_len"]
    output_len = config["output_len"]
    stride = config["stride"]
    train_end, val_end = _split_series_indices(len(frame), config["train_ratio"], config["val_ratio"])

    scalers = SequenceScalers()
    scalers.fit(features[:train_end])
    scaled_features = scalers.transform_features(features)

    use_wavelet = config["model"] == "improved"
    train_x, train_residual_y, train_future, train_wavelet, train_day_of_year = _build_windows(
        scaled_features,
        future_features,
        day_of_year_values,
        target,
        target_start=input_len,
        target_end=train_end,
        input_len=input_len,
        output_len=output_len,
        stride=stride,
        use_wavelet=use_wavelet,
    )
    scalers.fit_residuals(train_residual_y)

    seasonal_prior = _fit_day_of_year_prior(train_day_of_year, train_residual_y)
    train_seasonal = _lookup_day_of_year_prior(train_day_of_year, seasonal_prior)

    val_x, val_residual_y, val_future, val_wavelet, val_day_of_year = _build_windows(
        scaled_features,
        future_features,
        day_of_year_values,
        target,
        target_start=train_end,
        target_end=val_end,
        input_len=input_len,
        output_len=output_len,
        stride=stride,
        use_wavelet=use_wavelet,
    )
    test_x, test_residual_y, test_future, test_wavelet, test_day_of_year = _build_windows(
        scaled_features,
        future_features,
        day_of_year_values,
        target,
        target_start=val_end,
        target_end=len(frame),
        input_len=input_len,
        output_len=output_len,
        stride=stride,
        use_wavelet=use_wavelet,
    )
    train_y = scalers.transform_residuals(train_residual_y)
    val_y = scalers.transform_residuals(val_residual_y)
    test_y = scalers.transform_residuals(test_residual_y)
    val_seasonal = _lookup_day_of_year_prior(val_day_of_year, seasonal_prior)
    test_seasonal = _lookup_day_of_year_prior(test_day_of_year, seasonal_prior)
    train_seasonal = scalers.transform_residuals(train_seasonal)
    val_seasonal = scalers.transform_residuals(val_seasonal)
    test_seasonal = scalers.transform_residuals(test_seasonal)
    if use_wavelet:
        scalers.fit_wavelets(train_wavelet)
        train_wavelet = scalers.transform_wavelets(train_wavelet)
        val_wavelet = scalers.transform_wavelets(val_wavelet)
        test_wavelet = scalers.transform_wavelets(test_wavelet)

    window_dir.mkdir(parents=True, exist_ok=True)
    _save_windows(window_dir / "train.npz", train_x, train_y, train_future, train_wavelet, train_seasonal)
    _save_windows(window_dir / "val.npz", val_x, val_y, val_future, val_wavelet, val_seasonal)
    _save_windows(window_dir / "test.npz", test_x, test_y, test_future, test_wavelet, test_seasonal)
    scalers.save(window_dir)

    return {
        "train": PowerSequenceDataset(train_x, train_y, train_future, train_wavelet, train_seasonal),
        "val": PowerSequenceDataset(val_x, val_y, val_future, val_wavelet, val_seasonal),
        "test": PowerSequenceDataset(test_x, test_y, test_future, test_wavelet, test_seasonal),
        "feature_dim": train_x.shape[-1],
        "wavelet_dim": 0 if train_wavelet is None else train_wavelet.shape[-1],
        "future_feature_dim": train_future.shape[-1],
        "target_feature_index": feature_columns.index(target_column),
        "scalers": scalers,
        "window_dir": window_dir,
    }


def load_sequence_data(config: dict, project_dir: Path) -> dict:
    window_dir = project_dir / config["window_dir"]
    train_data = np.load(window_dir / "train.npz")
    val_data = np.load(window_dir / "val.npz")
    test_data = np.load(window_dir / "test.npz")
    scalers = SequenceScalers.load(window_dir)
    return {
        "train": PowerSequenceDataset(train_data["x"], train_data["y"], train_data["future"], _load_optional(train_data, "wavelet"), _load_optional(train_data, "seasonal")),
        "val": PowerSequenceDataset(val_data["x"], val_data["y"], val_data["future"], _load_optional(val_data, "wavelet"), _load_optional(val_data, "seasonal")),
        "test": PowerSequenceDataset(test_data["x"], test_data["y"], test_data["future"], _load_optional(test_data, "wavelet"), _load_optional(test_data, "seasonal")),
        "feature_dim": train_data["x"].shape[-1],
        "wavelet_dim": 0 if "wavelet" not in train_data.files else train_data["wavelet"].shape[-1],
        "future_feature_dim": train_data["future"].shape[-1],
        "target_feature_index": config["feature_columns"].index(config["target_column"]),
        "scalers": scalers,
        "window_dir": window_dir,
    }


def _split_series_indices(row_count: int, train_ratio: float, val_ratio: float) -> tuple[int, int]:
    train_end = int(row_count * train_ratio)
    val_end = train_end + int(row_count * val_ratio)
    if not 0 < train_end < val_end < row_count:
        raise ValueError("Invalid train/val/test ratios.")
    return train_end, val_end


def _build_windows(
    features: np.ndarray,
    future_features: np.ndarray,
    day_of_year_values: np.ndarray,
    target: np.ndarray,
    target_start: int,
    target_end: int,
    input_len: int,
    output_len: int,
    stride: int,
    use_wavelet: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    x_windows: list[np.ndarray] = []
    y_windows: list[np.ndarray] = []
    future_feature_windows: list[np.ndarray] = []
    day_of_year_windows: list[np.ndarray] = []
    wavelet_windows: list[np.ndarray] = []
    max_output_start = target_end - output_len

    if target_start > max_output_start:
        raise ValueError("No windows were built. Check input_len, output_len, and split ratios.")

    for output_start in range(target_start, max_output_start + 1, stride):
        input_start = output_start - input_len
        if input_start < 0:
            continue
        output_end = output_start + output_len
        previous_target_value = target[output_start - 1]
        future_target = target[output_start:output_end]
        x_windows.append(features[input_start:output_start])
        y_windows.append(future_target - previous_target_value)
        future_feature_windows.append(future_features[output_start:output_end])
        day_of_year_windows.append(day_of_year_values[output_start:output_end])
        if use_wavelet:
            wavelet_windows.append(_build_haar_modes(target[input_start:output_start]))

    wavelet_array = np.stack(wavelet_windows) if use_wavelet else None
    return (
        np.stack(x_windows),
        np.stack(y_windows),
        np.stack(future_feature_windows),
        wavelet_array,
        np.stack(day_of_year_windows),
    )


def _fit_day_of_year_prior(day_of_year_windows: np.ndarray, residual_windows: np.ndarray) -> np.ndarray:
    prior_sum = np.zeros(DAY_OF_YEAR_INDEX_SIZE, dtype=np.float64)
    prior_count = np.zeros(DAY_OF_YEAR_INDEX_SIZE, dtype=np.float64)
    np.add.at(prior_sum, day_of_year_windows.reshape(-1), residual_windows.reshape(-1))
    np.add.at(prior_count, day_of_year_windows.reshape(-1), 1.0)
    global_mean = residual_windows.mean()
    return np.divide(prior_sum, prior_count, out=np.full_like(prior_sum, global_mean), where=prior_count > 0)


def _lookup_day_of_year_prior(day_of_year_windows: np.ndarray, prior: np.ndarray) -> np.ndarray:
    return prior[day_of_year_windows]


def _build_haar_modes(values: np.ndarray) -> np.ndarray:
    approximation = values.astype(np.float64)
    detail_modes = []
    for level in range(3):
        smooth = _moving_average(approximation, window_size=2 ** (level + 1))
        detail_modes.append(approximation - smooth)
        approximation = smooth
    # 小波分支只使用输入窗口内部信息，避免预处理阶段看到未来标签。
    modes = [approximation, *detail_modes]
    return np.stack(modes, axis=-1)


def _moving_average(values: np.ndarray, window_size: int) -> np.ndarray:
    pad_left = window_size // 2
    pad_right = window_size - 1 - pad_left
    padded = np.pad(values, (pad_left, pad_right), mode="edge")
    kernel = np.ones(window_size, dtype=np.float64) / window_size
    return np.convolve(padded, kernel, mode="valid")


def _save_windows(
    path: Path,
    features: np.ndarray,
    targets: np.ndarray,
    future_features: np.ndarray,
    wavelet_features: np.ndarray | None,
    seasonal_features: np.ndarray | None,
) -> None:
    arrays = {"x": features, "y": targets, "future": future_features}
    if seasonal_features is not None:
        arrays["seasonal"] = seasonal_features
    if wavelet_features is None:
        np.savez_compressed(path, **arrays)
        return
    arrays["wavelet"] = wavelet_features
    np.savez_compressed(path, **arrays)


def _load_optional(data: np.lib.npyio.NpzFile, key: str) -> np.ndarray | None:
    if key not in data.files:
        return None
    return data[key]


def _validate_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing_columns = [column for column in columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing columns in input data: {missing_columns}")
