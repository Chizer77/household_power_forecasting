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
    "improved": "Wavelet Mode Cross-Attention Forecaster",
}
HORIZON_LABELS = {
    "short": "90-day forecasting",
    "long": "365-day forecasting",
}
COLORS = {
    "truth": "#1f2937",
    "lstm": "#2563eb",
    "transformer": "#dc2626",
    "improved": "#059669",
}


def main() -> None:
    REPORT_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    _copy_architecture_figures()
    _write_metrics_table()
    for horizon in HORIZON_LABELS:
        _plot_model_comparison(horizon)
    _write_ablation_table()


def _copy_architecture_figures() -> None:
    for figure_name in ["baseline_architecture.png", "improved_architecture.png"]:
        source = PROJECT_DIR / "figures" / figure_name
        if source.exists():
            shutil.copy2(source, REPORT_FIGURE_DIR / figure_name)


def _write_metrics_table() -> None:
    rows = []
    for horizon in ["short", "long"]:
        for model_name in ["lstm", "transformer", "improved"]:
            summary_path = PROJECT_DIR / "outputs" / model_name / horizon / "metrics_summary.json"
            summary = _read_json(summary_path)
            rows.append(
                {
                    "model": MODEL_LABELS[model_name],
                    "horizon": "90" if horizon == "short" else "365",
                    "mse": _format_mean_std(summary["mse_mean"], summary["mse_std"]),
                    "rmse": _format_mean_std(summary["rmse_mean"], summary["rmse_std"]),
                    "mae": _format_mean_std(summary["mae_mean"], summary["mae_std"]),
                }
            )

    table_lines = [
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"预测长度 & 模型 & MSE $\downarrow$ & RMSE $\downarrow$ & MAE $\downarrow$ \\",
        r"\midrule",
    ]
    for row in rows:
        table_lines.append(
            f"{row['horizon']} 天 & {row['model']} & {row['mse']} & {row['rmse']} & {row['mae']} \\\\"
        )
    table_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (REPORT_TABLE_DIR / "main_metrics.tex").write_text("\n".join(table_lines) + "\n", encoding="utf-8")


def _plot_model_comparison(horizon: str) -> None:
    figure, axis = plt.subplots(figsize=(12, 5))
    truth = None
    steps = None

    for model_name in ["lstm", "transformer", "improved"]:
        summary = _summarize_runs(PROJECT_DIR / "outputs" / model_name / horizon)
        if truth is None:
            truth = summary["target"]
            steps = np.arange(len(truth))
            axis.plot(steps, truth, label="Ground Truth", color=COLORS["truth"], linewidth=1.7)
        axis.plot(
            steps,
            summary["prediction_median"],
            label=MODEL_LABELS[model_name],
            color=COLORS[model_name],
            linewidth=1.25,
        )
        axis.fill_between(
            steps,
            summary["prediction_median"] - summary["prediction_std"],
            summary["prediction_median"] + summary["prediction_std"],
            color=COLORS[model_name],
            alpha=0.08,
        )

    axis.set_xlabel("Test day index")
    axis.set_ylabel("Global active power (kWh)")
    axis.set_title(HORIZON_LABELS[horizon])
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=2)
    figure.tight_layout()
    figure.savefig(REPORT_FIGURE_DIR / f"{horizon}_model_comparison.png", dpi=220)
    plt.close(figure)


def _summarize_runs(output_dir: Path) -> dict[str, np.ndarray]:
    run_summaries = []
    target = None
    for prediction_file in sorted(output_dir.glob("run_*/predictions.npz")):
        data = np.load(prediction_file)
        summary = _summarize_overlapping_windows(data["prediction"], data["target"])
        run_summaries.append(summary["prediction_median"])
        if target is None:
            target = summary["target"]
        elif not np.allclose(target, summary["target"], atol=1e-4):
            raise ValueError(f"Target mismatch across runs under {output_dir}.")

    if not run_summaries:
        raise FileNotFoundError(f"No predictions found under {output_dir}.")

    predictions = np.stack(run_summaries, axis=0)
    return {
        "prediction_median": np.median(predictions, axis=0),
        "prediction_std": np.std(predictions, axis=0),
        "target": target,
    }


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
            "Full model",
            PROJECT_DIR / "outputs" / "improved" / "long" / "metrics_summary.json",
            "完整结构",
            "小波特征、趋势/季节分解和季节先验均保留",
        ),
        (
            "No wavelet features",
            PROJECT_DIR / "outputs" / "ablations" / "improved_long_no_wavelet" / "metrics_summary.json",
            "关闭小波特征",
            "检验多尺度历史信息的贡献",
        ),
        (
            "No seasonal prior",
            PROJECT_DIR / "outputs" / "ablations" / "improved_long_no_seasonal_prior" / "metrics_summary.json",
            "关闭季节先验",
            "检验训练集 day-of-year 残差先验的贡献",
        ),
    ]

    table_lines = [
        r"\begin{tabular}{llcccl}",
        r"\toprule",
        r"变体 & 设置 & MSE $\downarrow$ & RMSE $\downarrow$ & MAE $\downarrow$ & 说明 \\",
        r"\midrule",
    ]
    for name, summary_path, setting, note in ablation_rows:
        summary = _read_json(summary_path)
        table_lines.append(
            f"{name} & {setting} & "
            f"{_format_mean_std(summary['mse_mean'], summary['mse_std'])} & "
            f"{_format_mean_std(summary['rmse_mean'], summary['rmse_std'])} & "
            f"{_format_mean_std(summary['mae_mean'], summary['mae_std'])} & "
            f"{note} \\\\"
        )
    table_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (REPORT_TABLE_DIR / "ablation_metrics.tex").write_text("\n".join(table_lines) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _format_mean_std(mean_value: float, std_value: float) -> str:
    return f"{mean_value:.2f} $\\pm$ {std_value:.2f}"


if __name__ == "__main__":
    sys.exit(main())
