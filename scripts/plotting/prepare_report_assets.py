from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_DIR.parent / "household_power_report"
REPORT_FIGURE_DIR = REPORT_DIR / "figures"
REPORT_TABLE_DIR = REPORT_DIR / "tables"

MODEL_LABELS = {
    "lstm": "LSTM",
    "transformer": "Transformer",
    "improved": "Ours",
}
COLORS = {
    "truth": "#1f2937",
    "lstm": "#2563eb",
    "transformer": "#dc2626",
    "improved": "#059669",
}
LINE_STYLES = {
    "lstm": "--",
    "transformer": "-.",
    "improved": "-",
}


def main() -> None:
    REPORT_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    _set_publication_style()
    _copy_architecture_figures()
    _write_metrics_table()
    for horizon in ["short", "long"]:
        _plot_model_comparison(horizon)
    _write_ablation_table()


def _copy_architecture_figures() -> None:
    for figure_name in ["baseline_architecture.png", "improved_architecture.png"]:
        source = PROJECT_DIR / "figures" / figure_name
        if source.exists():
            shutil.copy2(source, REPORT_FIGURE_DIR / figure_name)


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
            "lines.linewidth": 1.4,
        }
    )


def _write_metrics_table() -> None:
    rows: dict[str, dict[str, dict[str, str]]] = {"short": {}, "long": {}}
    for horizon in ["short", "long"]:
        for model_name in ["lstm", "transformer", "improved"]:
            summary_path = PROJECT_DIR / "outputs" / model_name / horizon / "metrics_summary.json"
            summary = _read_json(summary_path)
            rows[horizon][model_name] = {
                "model": MODEL_LABELS[model_name],
                "mse": _format_mean_std(summary["mse_mean"], summary["mse_std"]),
                "rmse": _format_mean_std(summary["rmse_mean"], summary["rmse_std"]),
                "mae": _format_mean_std(summary["mae_mean"], summary["mae_std"]),
            }

    table_lines = [
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"预测长度 & 模型 & MSE $\downarrow$ & RMSE $\downarrow$ & MAE $\downarrow$ \\",
        r"\midrule",
        _format_metrics_row(r"\multirow{3}{*}{90 天}", rows["short"]["lstm"]),
        _format_metrics_row("", rows["short"]["transformer"]),
        _format_metrics_row("", rows["short"]["improved"], bold=True),
        r"\midrule",
        _format_metrics_row(r"\multirow{3}{*}{365 天}", rows["long"]["lstm"]),
        _format_metrics_row("", rows["long"]["transformer"]),
        _format_metrics_row("", rows["long"]["improved"], bold=True),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (REPORT_TABLE_DIR / "main_metrics.tex").write_text("\n".join(table_lines) + "\n", encoding="utf-8")


def _format_metrics_row(horizon_label: str, row: dict[str, str], bold: bool = False) -> str:
    mse = _bold(row["mse"]) if bold else row["mse"]
    rmse = _bold(row["rmse"]) if bold else row["rmse"]
    mae = _bold(row["mae"]) if bold else row["mae"]
    return f"{horizon_label} & {row['model']} & {mse} & {rmse} & {mae} \\\\"


def _bold(value: str) -> str:
    return f"\\textbf{{{value}}}"


def _plot_model_comparison(horizon: str) -> None:
    figure, axis = plt.subplots(figsize=(6.8, 4.2))
    truth = None
    steps = None
    y_series = []

    for model_name in ["lstm", "transformer", "improved"]:
        summary = _summarize_runs(PROJECT_DIR / "outputs" / model_name / horizon)
        if truth is None:
            truth = summary["target"]
            steps = np.arange(len(truth))
            y_series.append(truth)
            axis.plot(steps, truth, label="Ground Truth", color=COLORS["truth"], linewidth=0.85, alpha=0.85, zorder=1)
        lower_bound = summary["prediction_median"] - summary["prediction_std"]
        upper_bound = summary["prediction_median"] + summary["prediction_std"]
        y_series.extend([lower_bound, upper_bound])
        axis.fill_between(
            steps,
            lower_bound,
            upper_bound,
            color=COLORS[model_name],
            alpha=0.22 if model_name == "improved" else 0.16,
            linewidth=0,
            zorder=2,
        )
        axis.plot(
            steps,
            summary["prediction_median"],
            label=MODEL_LABELS[model_name],
            color=COLORS[model_name],
            linestyle=LINE_STYLES[model_name],
            linewidth=1.0,
            zorder=4 if model_name == "improved" else 3,
        )

    axis.set_xlabel("Test Day")
    axis.set_ylabel("Global active power (kWh)")
    _set_y_margin(axis, y_series)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", alpha=0.18, linewidth=0.6)
    axis.grid(axis="x", alpha=0.08, linewidth=0.5)
    axis.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.08), frameon=False, handlelength=2.2)
    figure.tight_layout()
    figure.savefig(REPORT_FIGURE_DIR / f"{horizon}_model_comparison.png", dpi=300)
    plt.close(figure)


def _set_y_margin(axis, series_list: list[np.ndarray]) -> None:
    values = np.concatenate([np.asarray(series, dtype=float) for series in series_list])
    y_min = float(np.nanmin(values))
    y_max = float(np.nanmax(values))
    padding = max((y_max - y_min) * 0.08, 0.12)
    axis.set_ylim(y_min - padding, y_max + padding)


def _summarize_runs(output_dir: Path) -> dict[str, np.ndarray]:
    run_predictions = []
    target = None
    for prediction_file in sorted(output_dir.glob("run_*/predictions.npz")):
        data = np.load(prediction_file)
        collapsed = _collapse_overlapping_windows(data["prediction"], data["target"])
        run_predictions.append(collapsed["prediction"])
        if target is None:
            target = collapsed["target"]
        elif not np.allclose(target, collapsed["target"], atol=1e-4):
            raise ValueError(f"Target mismatch across runs under {output_dir}.")

    if not run_predictions:
        raise FileNotFoundError(f"No predictions found under {output_dir}.")

    predictions = np.stack(run_predictions, axis=0)
    return {
        "prediction_median": np.median(predictions, axis=0),
        "prediction_std": np.std(predictions, axis=0),
        "target": target,
    }


def _collapse_overlapping_windows(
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
        "prediction": np.array([np.median(values) for values in prediction_values]),
        "target": _collapse_targets(target_values),
    }


def _collapse_targets(target_values: list[list[float]]) -> np.ndarray:
    targets = []
    for values in target_values:
        if np.ptp(values) > 1e-4:
            raise ValueError("Targets for the same test day are not identical.")
        targets.append(values[0])
    return np.array(targets)


def _write_ablation_table() -> None:
    ablation_rows = [
        (
            "short",
            "Full model",
            PROJECT_DIR / "outputs" / "improved" / "short" / "metrics_summary.json",
        ),
        (
            "short",
            "No wavelet features",
            PROJECT_DIR / "outputs" / "ablations" / "short_without_wavelet" / "metrics_summary.json",
        ),
        (
            "short",
            "No low-frequency trend",
            PROJECT_DIR / "outputs" / "ablations" / "short_without_trend" / "metrics_summary.json",
        ),
        (
            "short",
            "No seasonal prior",
            PROJECT_DIR / "outputs" / "ablations" / "short_without_seasonal_prior" / "metrics_summary.json",
        ),
        (
            "long",
            "Full model",
            PROJECT_DIR / "outputs" / "improved" / "long" / "metrics_summary.json",
        ),
        (
            "long",
            "No wavelet features",
            PROJECT_DIR / "outputs" / "ablations" / "long_without_wavelet" / "metrics_summary.json",
        ),
        (
            "long",
            "No low-frequency trend",
            PROJECT_DIR / "outputs" / "ablations" / "long_without_trend" / "metrics_summary.json",
        ),
        (
            "long",
            "No seasonal prior",
            PROJECT_DIR / "outputs" / "ablations" / "long_without_seasonal_prior" / "metrics_summary.json",
        ),
    ]

    rows_by_horizon: dict[str, list[dict[str, str]]] = {"short": [], "long": []}
    for horizon, name, summary_path in ablation_rows:
        summary = _read_json(summary_path)
        rows_by_horizon[horizon].append(
            {
                "variant": name,
                "mse_mean": summary["mse_mean"],
                "rmse_mean": summary["rmse_mean"],
                "mae_mean": summary["mae_mean"],
                "mse": _format_mean_std(summary["mse_mean"], summary["mse_std"]),
                "rmse": _format_mean_std(summary["rmse_mean"], summary["rmse_std"]),
                "mae": _format_mean_std(summary["mae_mean"], summary["mae_std"]),
            }
        )

    table_lines = [
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"预测长度 & 变体 & MSE $\downarrow$ & RMSE $\downarrow$ & MAE $\downarrow$ \\",
        r"\midrule",
        *_format_ablation_block(r"\multirow{4}{*}{90 天}", rows_by_horizon["short"]),
        r"\midrule",
        *_format_ablation_block(r"\multirow{4}{*}{365 天}", rows_by_horizon["long"]),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (REPORT_TABLE_DIR / "ablation_metrics.tex").write_text("\n".join(table_lines) + "\n", encoding="utf-8")


def _format_ablation_block(horizon_label: str, rows: list[dict[str, str]]) -> list[str]:
    table_rows = []
    best_values = {
        "mse": min(row["mse_mean"] for row in rows),
        "rmse": min(row["rmse_mean"] for row in rows),
        "mae": min(row["mae_mean"] for row in rows),
    }
    for index, row in enumerate(rows):
        label = horizon_label if index == 0 else ""
        mse = _bold_if_best(row["mse"], row["mse_mean"], best_values["mse"])
        rmse = _bold_if_best(row["rmse"], row["rmse_mean"], best_values["rmse"])
        mae = _bold_if_best(row["mae"], row["mae_mean"], best_values["mae"])
        table_rows.append(f"{label} & {row['variant']} & {mse} & {rmse} & {mae} \\\\")
    return table_rows


def _bold_if_best(text: str, value: float, best_value: float) -> str:
    if abs(value - best_value) < 1e-12:
        return _bold(text)
    return text


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _format_mean_std(mean_value: float, std_value: float) -> str:
    return f"{mean_value:.2f} $\\pm$ {std_value:.2f}"


if __name__ == "__main__":
    sys.exit(main())
