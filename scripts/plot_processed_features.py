import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

SCRIPT_PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_PROJECT_DIR))

from scripts.paths import DAILY_POWER_PATH, MONTHLY_WEATHER_PATH, PROJECT_DIR


POWER_COLUMNS = [
    ("global_active_power", "Global active power (daily sum)"),
    ("global_reactive_power", "Global reactive power (daily sum)"),
    ("voltage", "Voltage (daily mean)"),
    ("global_intensity", "Global intensity (daily mean)"),
    ("sub_metering_remainder", "Sub metering remainder (daily sum)"),
]

WEATHER_COLUMNS = [
    ("rr", "Rainfall RR (monthly mean, mm)"),
    ("rain_days_ge_1mm", "Rain days >= 1mm"),
    ("rain_days_ge_10mm", "Rain days >= 10mm"),
    ("fog_days", "Fog days"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot representative processed power and weather features.")
    parser.add_argument("--power", type=Path, default=DAILY_POWER_PATH, help="Daily power CSV file.")
    parser.add_argument("--weather", type=Path, default=MONTHLY_WEATHER_PATH, help="Monthly weather CSV file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "figures",
        help="Directory for output PNG figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _require_file(args.power)
    _require_file(args.weather)

    power_data = pd.read_csv(args.power, parse_dates=["date"])
    weather_data = pd.read_csv(args.weather, parse_dates=["month"])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    power_figure = args.output_dir / "daily_power_features.png"
    weather_figure = args.output_dir / "monthly_weather_features.png"

    _plot_feature_group(power_data, "date", POWER_COLUMNS, "Daily Power Features", power_figure)
    _plot_feature_group(weather_data, "month", WEATHER_COLUMNS, "Monthly Weather Features", weather_figure)

    print(f"Wrote {power_figure}")
    print(f"Wrote {weather_figure}")


def _require_file(path: Path) -> None:
    if path.exists():
        return

    raise FileNotFoundError(
        f"Missing input file: {path}. Run preprocessing scripts before plotting."
    )


def _plot_feature_group(
    data: pd.DataFrame,
    date_column: str,
    columns: list[tuple[str, str]],
    title: str,
    output_path: Path,
) -> None:
    missing_columns = [column_name for column_name, _ in columns if column_name not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing columns in {output_path.name}: {missing_columns}")

    figure, axes = plt.subplots(len(columns), 1, figsize=(12, 2.5 * len(columns)), sharex=True)
    if len(columns) == 1:
        axes = [axes]

    for axis, (column_name, label) in zip(axes, columns, strict=True):
        axis.plot(data[date_column], data[column_name], linewidth=1.2)
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.3)

    locator = mdates.AutoDateLocator()
    formatter = mdates.ConciseDateFormatter(locator)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(formatter)
    axes[-1].set_xlabel("Date")

    # 多子图共享横轴，紧凑布局能减少标签互相遮挡。
    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
