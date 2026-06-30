from pathlib import Path

import numpy as np
import pandas as pd
import pywt

from datasets.scalers import SequenceScalers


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
        if self.wavelet_features is None and self.seasonal_features is not None:
            # seasonal prior 单独启用时仍保持 5 项 batch，避免训练端把 seasonal 误判为 wavelet。
            self.wavelet_features = np.zeros((len(self.features), self.features.shape[1], 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int):
        items = [self.features[index], self.targets[index], self.future_features[index]]
        if self.wavelet_features is not None:
            items.append(self.wavelet_features[index])
        if self.seasonal_features is not None:
            items.append(self.seasonal_features[index])
        if len(items) > 3:
            return tuple(items)
        return self.features[index], self.targets[index], self.future_features[index]


def prepare_sequence_data(config: dict, project_dir: Path) -> dict:
    data_path = project_dir / config["data_path"]
    window_dir = project_dir / config["window_dir"]
    frame = pd.read_csv(data_path, parse_dates=["date"]).sort_values("date")

    feature_columns = config["feature_columns"]
    future_feature_columns = config["future_feature_columns"]
    target_column = config["target_column"]
    _validate_columns(frame, [*feature_columns, target_column, *future_feature_columns])

    features = frame[feature_columns].to_numpy(dtype=np.float64)
    future_features = frame[future_feature_columns].to_numpy(dtype=np.float64)
    target = frame[target_column].to_numpy(dtype=np.float64)
    day_of_year = frame["date"].dt.dayofyear.to_numpy(dtype=np.int64)

    input_len = config["input_len"]
    output_len = config["output_len"]
    stride = config["stride"]
    target_mode = config.get("target_mode", "residual")
    if target_mode not in {"residual", "direct"}:
        raise ValueError(f"Unsupported target_mode: {target_mode}")
    train_end, val_end = _split_series_indices(len(frame), config["train_ratio"], config["val_ratio"])

    scalers = SequenceScalers()
    scalers.fit(features[:train_end])
    scaled_features = scalers.transform_features(features)

    is_improved_model = config["model"] == "improved"
    use_wavelet = is_improved_model and config.get("use_wavelet_features", False)
    use_seasonal_prior = is_improved_model and config.get("use_seasonal_prior", False)
    seasonal_prior = _fit_day_of_year_prior(day_of_year[:train_end], target[:train_end]) if use_seasonal_prior else None
    wavelet_name = config.get("wavelet_name", "db4")
    wavelet_level = int(config.get("wavelet_level", 3))
    train_x, train_target_y, train_future, train_wavelet, train_seasonal = _build_windows(
        scaled_features,
        future_features,
        target,
        day_of_year,
        target_start=input_len,
        target_end=train_end,
        input_len=input_len,
        output_len=output_len,
        stride=stride,
        use_wavelet=use_wavelet,
        wavelet_name=wavelet_name,
        wavelet_level=wavelet_level,
        target_mode=target_mode,
        seasonal_prior=seasonal_prior,
    )
    scalers.fit_targets(train_target_y)

    val_x, val_target_y, val_future, val_wavelet, val_seasonal = _build_windows(
        scaled_features,
        future_features,
        target,
        day_of_year,
        target_start=train_end,
        target_end=val_end,
        input_len=input_len,
        output_len=output_len,
        stride=stride,
        use_wavelet=use_wavelet,
        wavelet_name=wavelet_name,
        wavelet_level=wavelet_level,
        target_mode=target_mode,
        seasonal_prior=seasonal_prior,
    )
    test_x, test_target_y, test_future, test_wavelet, test_seasonal = _build_windows(
        scaled_features,
        future_features,
        target,
        day_of_year,
        target_start=val_end,
        target_end=len(frame),
        input_len=input_len,
        output_len=output_len,
        stride=stride,
        use_wavelet=use_wavelet,
        wavelet_name=wavelet_name,
        wavelet_level=wavelet_level,
        target_mode=target_mode,
        seasonal_prior=seasonal_prior,
    )
    train_y = scalers.transform_targets(train_target_y)
    val_y = scalers.transform_targets(val_target_y)
    test_y = scalers.transform_targets(test_target_y)
    if use_seasonal_prior:
        train_seasonal = scalers.transform_targets(train_seasonal)
        val_seasonal = scalers.transform_targets(val_seasonal)
        test_seasonal = scalers.transform_targets(test_seasonal)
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
        "train": _load_dataset_from_npz(train_data),
        "val": _load_dataset_from_npz(val_data),
        "test": _load_dataset_from_npz(test_data),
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
    target: np.ndarray,
    day_of_year: np.ndarray,
    target_start: int,
    target_end: int,
    input_len: int,
    output_len: int,
    stride: int,
    use_wavelet: bool,
    wavelet_name: str,
    wavelet_level: int,
    target_mode: str,
    seasonal_prior: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    x_windows: list[np.ndarray] = []
    y_windows: list[np.ndarray] = []
    future_feature_windows: list[np.ndarray] = []
    wavelet_windows: list[np.ndarray] = []
    seasonal_windows: list[np.ndarray] = []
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
        if target_mode == "direct":
            y_windows.append(future_target)
        else:
            y_windows.append(future_target - previous_target_value)
        future_feature_windows.append(future_features[output_start:output_end])
        if use_wavelet:
            wavelet_windows.append(_build_wavelet_modes(target[input_start:output_start], wavelet_name, wavelet_level))
        if seasonal_prior is not None:
            seasonal_windows.append(seasonal_prior[day_of_year[output_start:output_end] - 1])

    wavelet_array = np.stack(wavelet_windows) if use_wavelet else None
    seasonal_array = np.stack(seasonal_windows) if seasonal_prior is not None else None
    return (
        np.stack(x_windows),
        np.stack(y_windows),
        np.stack(future_feature_windows),
        wavelet_array,
        seasonal_array,
    )


def _fit_day_of_year_prior(day_of_year: np.ndarray, target: np.ndarray) -> np.ndarray:
    prior = pd.Series(target).groupby(day_of_year).mean().reindex(range(1, 367))
    prior = prior.interpolate(limit_direction="both").fillna(float(np.mean(target)))
    return prior.to_numpy(dtype=np.float64)


def _build_wavelet_modes(values: np.ndarray, wavelet_name: str, wavelet_level: int) -> np.ndarray:
    # 每个窗口单独分解，只使用历史输入，避免全序列小波分解引入未来信息。
    signal = values.astype(np.float64)
    wavelet = pywt.Wavelet(wavelet_name)
    max_level = pywt.dwt_max_level(signal.size, wavelet.dec_len)
    level = max(1, min(wavelet_level, max_level))
    coefficients = pywt.wavedec(signal, wavelet, mode="periodization", level=level)

    modes = []
    for coefficient_index in range(len(coefficients)):
        isolated_coefficients = [np.zeros_like(coefficient) for coefficient in coefficients]
        isolated_coefficients[coefficient_index] = coefficients[coefficient_index]
        reconstructed = pywt.waverec(isolated_coefficients, wavelet, mode="periodization")[: signal.size]
        modes.append(reconstructed)
    return np.stack(modes, axis=-1)


def _save_windows(
    path: Path,
    features: np.ndarray,
    targets: np.ndarray,
    future_features: np.ndarray,
    wavelet_features: np.ndarray | None,
    seasonal_features: np.ndarray | None,
) -> None:
    arrays = {"x": features, "y": targets, "future": future_features}
    if wavelet_features is not None:
        arrays["wavelet"] = wavelet_features
    if seasonal_features is not None:
        arrays["seasonal"] = seasonal_features
    np.savez_compressed(path, **arrays)


def _load_optional(data: np.lib.npyio.NpzFile, key: str) -> np.ndarray | None:
    if key not in data.files:
        return None
    return data[key]


def _load_dataset_from_npz(data: np.lib.npyio.NpzFile) -> PowerSequenceDataset:
    return PowerSequenceDataset(
        data["x"],
        data["y"],
        data["future"],
        _load_optional(data, "wavelet"),
        _load_optional(data, "seasonal"),
    )


def _validate_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing_columns = [column for column in columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing columns in input data: {missing_columns}")
