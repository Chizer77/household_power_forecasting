from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def _set_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "SimSun"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )


def plot_all_test_predictions(
    prediction: np.ndarray,
    target: np.ndarray,
    output_path: Path,
) -> None:
    summary = _summarize_overlapping_windows(prediction, target)
    plot_prediction_band(summary, output_path)


def plot_prediction_band(summary: dict[str, np.ndarray], output_path: Path) -> None:
    _set_publication_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(len(summary["target"]))
    lower_bound = summary["prediction_median"] - summary["prediction_std"]
    upper_bound = summary["prediction_median"] + summary["prediction_std"]
    truth_color = "#1f2937"
    prediction_color = "#059669"

    figure, axis = plt.subplots(figsize=(6.8, 4.2))
    axis.plot(steps, summary["target"], label="Ground Truth", color=truth_color, linewidth=0.85, alpha=0.85, zorder=1)
    axis.fill_between(
        steps,
        lower_bound,
        upper_bound,
        color=prediction_color,
        alpha=0.22,
        linewidth=0,
        label=r"Prediction $\pm$ 1 std",
        zorder=2,
    )
    axis.plot(steps, summary["prediction_median"], label="Prediction", color=prediction_color, linewidth=1.0, zorder=4)
    axis.set_xlabel("Test Day")
    axis.set_ylabel("Global active power (kWh)")
    _set_y_margin(axis, [summary["target"], lower_bound, upper_bound])
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", alpha=0.18, linewidth=0.6)
    axis.grid(axis="x", alpha=0.08, linewidth=0.5)
    axis.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False, handlelength=2.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def _set_y_margin(axis, series_list: list[np.ndarray]) -> None:
    values = np.concatenate([np.asarray(series, dtype=float) for series in series_list])
    y_min = float(np.nanmin(values))
    y_max = float(np.nanmax(values))
    padding = max((y_max - y_min) * 0.08, 0.12)
    axis.set_ylim(y_min - padding, y_max + padding)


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
