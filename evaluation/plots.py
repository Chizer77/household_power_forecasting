from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_all_test_predictions(
    prediction: np.ndarray,
    target: np.ndarray,
    output_path: Path,
) -> None:
    summary = _summarize_overlapping_windows(prediction, target)
    plot_prediction_band(summary, output_path)


def plot_prediction_band(summary: dict[str, np.ndarray], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(len(summary["target"]))
    lower_bound = summary["prediction_median"] - summary["prediction_std"]
    upper_bound = summary["prediction_median"] + summary["prediction_std"]
    truth_color = "#1f2937"
    prediction_color = "#2563eb"

    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(steps, summary["target"], label="ground truth", color=truth_color, linewidth=1.5)
    axis.plot(steps, summary["prediction_median"], label="prediction median", color=prediction_color, linewidth=1.3)
    axis.fill_between(
        steps,
        lower_bound,
        upper_bound,
        color=prediction_color,
        alpha=0.18,
        label="prediction +/- 1 std",
    )
    axis.set_xlabel("test day index")
    axis.set_ylabel("global active power")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _summarize_overlapping_windows(
    prediction: np.ndarray,
    target: np.ndarray,
) -> dict[str, np.ndarray]:
    window_count, output_len = prediction.shape
    total_len = window_count + output_len - 1
    prediction_values: list[list[float]] = [[] for _ in range(total_len)]
    target_values: list[list[float]] = [[] for _ in range(total_len)]

    for window_index in range(window_count):
        for step_index in range(output_len):
            day_index = window_index + step_index
            prediction_values[day_index].append(float(prediction[window_index, step_index]))
            target_values[day_index].append(float(target[window_index, step_index]))

    return {
        "prediction_median": np.array([np.median(values) for values in prediction_values]),
        "prediction_std": np.array([np.std(values) for values in prediction_values]),
        "target": _collapse_identical_targets(target_values),
    }


def _collapse_identical_targets(target_values: list[list[float]]) -> np.ndarray:
    collapsed_targets = []
    for values in target_values:
        if np.ptp(values) > 1e-4:
            raise ValueError("Targets for the same test day are not identical.")
        collapsed_targets.append(values[0])
    return np.array(collapsed_targets)
