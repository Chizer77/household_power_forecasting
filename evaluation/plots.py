from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_prediction_curve(prediction: np.ndarray, target: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(target.reshape(-1), label="ground truth", linewidth=1.5)
    axis.plot(prediction.reshape(-1), label="prediction", linewidth=1.2)
    axis.set_xlabel("prediction step")
    axis.set_ylabel("global active power")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_all_test_predictions(
    prediction: np.ndarray,
    target: np.ndarray,
    output_path: Path,
) -> None:
    averaged_prediction, averaged_target = _average_overlapping_windows(prediction, target)
    plot_prediction_curve(averaged_prediction, averaged_target, output_path)


def _average_overlapping_windows(
    prediction: np.ndarray,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    window_count, output_len = prediction.shape
    total_len = window_count + output_len - 1
    prediction_sum = np.zeros(total_len, dtype=float)
    target_sum = np.zeros(total_len, dtype=float)
    counts = np.zeros(total_len, dtype=float)

    # stride=1 时同一天会被多个窗口预测，取均值后才是一条完整 test 曲线。
    for window_index in range(window_count):
        end_index = window_index + output_len
        prediction_sum[window_index:end_index] += prediction[window_index]
        target_sum[window_index:end_index] += target[window_index]
        counts[window_index:end_index] += 1

    return prediction_sum / counts, target_sum / counts
