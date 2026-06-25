import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from evaluation.metrics import mae, mse, rmse
from utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate simple non-learning forecasting baselines.")
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    frame = pd.read_csv(PROJECT_DIR / config["data_path"], parse_dates=["date"]).sort_values("date")
    target = frame[config["target_column"]].to_numpy(dtype=np.float64)
    train_end, val_end = _split_series_indices(len(frame), config["train_ratio"], config["val_ratio"])
    windows = _collect_test_windows(target, val_end, len(frame), config["input_len"], config["output_len"], config["stride"])
    metrics = {
        "last_value": _evaluate_last_value(windows),
        "seasonal_7": _evaluate_seasonal(windows, period=7),
        "seasonal_30": _evaluate_seasonal(windows, period=30),
        "seasonal_365": _evaluate_seasonal(windows, period=365),
    }
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def _split_series_indices(row_count: int, train_ratio: float, val_ratio: float) -> tuple[int, int]:
    train_end = int(row_count * train_ratio)
    val_end = train_end + int(row_count * val_ratio)
    return train_end, val_end


def _collect_test_windows(
    target: np.ndarray,
    target_start: int,
    target_end: int,
    input_len: int,
    output_len: int,
    stride: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    windows = []
    max_output_start = target_end - output_len
    for output_start in range(target_start, max_output_start + 1, stride):
        input_start = output_start - input_len
        if input_start < 0:
            continue
        history = target[input_start:output_start]
        future = target[output_start : output_start + output_len]
        windows.append((history, future))
    return windows


def _evaluate_last_value(windows: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    predictions = []
    targets = []
    for history, future in windows:
        predictions.append(np.full_like(future, history[-1], dtype=np.float64))
        targets.append(future)
    return _summarize(predictions, targets)


def _evaluate_seasonal(windows: list[tuple[np.ndarray, np.ndarray]], period: int) -> dict:
    predictions = []
    targets = []
    for history, future in windows:
        if len(history) >= period:
            repeated = np.resize(history[-period:], len(future))
        else:
            # 历史不足一个周期时退化为最后值，避免引入未来信息。
            repeated = np.full_like(future, history[-1], dtype=np.float64)
        predictions.append(repeated)
        targets.append(future)
    return _summarize(predictions, targets)


def _summarize(predictions: list[np.ndarray], targets: list[np.ndarray]) -> dict:
    prediction = np.stack(predictions)
    target = np.stack(targets)
    return {
        "mse": mse(prediction, target),
        "rmse": rmse(prediction, target),
        "mae": mae(prediction, target),
    }


if __name__ == "__main__":
    main()
