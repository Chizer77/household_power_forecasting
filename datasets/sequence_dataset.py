from pathlib import Path

import numpy as np
import pandas as pd

from datasets.scalers import SequenceScalers


class PowerSequenceDataset:
    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.features = features.astype(np.float32)
        self.targets = targets.astype(np.float32)

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        return self.features[index], self.targets[index]


def prepare_sequence_data(config: dict, project_dir: Path) -> dict:
    data_path = project_dir / config["data_path"]
    window_dir = project_dir / config["window_dir"]
    frame = pd.read_csv(data_path, parse_dates=["date"]).sort_values("date")

    feature_columns = config["feature_columns"]
    target_column = config["target_column"]
    _validate_columns(frame, [*feature_columns, target_column])

    features = frame[feature_columns].to_numpy(dtype=np.float64)
    target = frame[target_column].to_numpy(dtype=np.float64)

    input_len = config["input_len"]
    output_len = config["output_len"]
    stride = config["stride"]
    train_end, val_end = _split_series_indices(len(frame), config["train_ratio"], config["val_ratio"])

    scalers = SequenceScalers()
    scalers.fit(features[:train_end], target[:train_end])
    scaled_features = scalers.transform_features(features)
    scaled_target = scalers.transform_target(target)

    train_x, train_y = _build_windows(
        scaled_features,
        scaled_target,
        target_start=input_len,
        target_end=train_end,
        input_len=input_len,
        output_len=output_len,
        stride=stride,
    )
    val_x, val_y = _build_windows(
        scaled_features,
        scaled_target,
        target_start=train_end,
        target_end=val_end,
        input_len=input_len,
        output_len=output_len,
        stride=stride,
    )
    test_x, test_y = _build_windows(
        scaled_features,
        scaled_target,
        target_start=val_end,
        target_end=len(frame),
        input_len=input_len,
        output_len=output_len,
        stride=stride,
    )

    window_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(window_dir / "train.npz", x=train_x, y=train_y)
    np.savez_compressed(window_dir / "val.npz", x=val_x, y=val_y)
    np.savez_compressed(window_dir / "test.npz", x=test_x, y=test_y)
    scalers.save(window_dir)

    return {
        "train": PowerSequenceDataset(train_x, train_y),
        "val": PowerSequenceDataset(val_x, val_y),
        "test": PowerSequenceDataset(test_x, test_y),
        "feature_dim": train_x.shape[-1],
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
        "train": PowerSequenceDataset(train_data["x"], train_data["y"]),
        "val": PowerSequenceDataset(val_data["x"], val_data["y"]),
        "test": PowerSequenceDataset(test_data["x"], test_data["y"]),
        "feature_dim": train_data["x"].shape[-1],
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
    target: np.ndarray,
    target_start: int,
    target_end: int,
    input_len: int,
    output_len: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    x_windows: list[np.ndarray] = []
    y_windows: list[np.ndarray] = []
    max_output_start = target_end - output_len

    if target_start > max_output_start:
        raise ValueError("No windows were built. Check input_len, output_len, and split ratios.")

    for output_start in range(target_start, max_output_start + 1, stride):
        input_start = output_start - input_len
        if input_start < 0:
            continue
        output_end = output_start + output_len
        x_windows.append(features[input_start:output_start])
        y_windows.append(target[output_start:output_end])

    return np.stack(x_windows), np.stack(y_windows)


def _validate_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing_columns = [column for column in columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Missing columns in input data: {missing_columns}")
