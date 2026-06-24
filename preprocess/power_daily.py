from pathlib import Path

import pandas as pd


MINUTES_PER_DAY = 1440
POWER_COLUMNS = [
    "Date",
    "Time",
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]

NUMERIC_POWER_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]

POWER_TO_ENERGY_COLUMNS = ["global_active_power", "global_reactive_power"]
WH_TO_KWH_COLUMNS = [
    "sub_metering_1",
    "sub_metering_2",
    "sub_metering_3",
    "sub_metering_remainder",
]


def build_daily_power(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Aggregate minute-level household power data into daily rows."""
    power_data = _load_power_data(input_path)
    power_data = _interpolate_missing_power_values(power_data)

    power_data["Sub_metering_remainder"] = (
        power_data["Global_active_power"] * 1000 / 60
        - power_data[["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].sum(axis=1)
    )
    power_data["date"] = power_data["timestamp"].dt.floor("D")

    daily_power = (
        power_data.groupby("date", as_index=False)
        .agg(
            global_active_power=("Global_active_power", "sum"),
            global_reactive_power=("Global_reactive_power", "sum"),
            voltage=("Voltage", "mean"),
            global_intensity=("Global_intensity", "mean"),
            sub_metering_1=("Sub_metering_1", "sum"),
            sub_metering_2=("Sub_metering_2", "sum"),
            sub_metering_3=("Sub_metering_3", "sum"),
            sub_metering_remainder=("Sub_metering_remainder", "sum"),
            minute_count=("timestamp", "count"),
            missing_value_count=("missing_value_count", "sum"),
        )
        .sort_values("date")
    )
    daily_power = daily_power[daily_power["minute_count"] == MINUTES_PER_DAY].copy()
    daily_power[POWER_TO_ENERGY_COLUMNS] = daily_power[POWER_TO_ENERGY_COLUMNS] / 60
    daily_power[WH_TO_KWH_COLUMNS] = daily_power[WH_TO_KWH_COLUMNS] / 1000

    output_path.parent.mkdir(parents=True, exist_ok=True)
    daily_power.to_csv(output_path, index=False)
    return daily_power


def _load_power_data(input_path: Path) -> pd.DataFrame:
    power_data = pd.read_csv(
        input_path,
        sep=";",
        usecols=POWER_COLUMNS,
        na_values=["?"],
        low_memory=False,
    )
    power_data["timestamp"] = pd.to_datetime(
        power_data["Date"] + " " + power_data["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )

    for column_name in NUMERIC_POWER_COLUMNS:
        power_data[column_name] = pd.to_numeric(power_data[column_name], errors="coerce")

    return power_data.dropna(subset=["timestamp"]).sort_values("timestamp")


def _interpolate_missing_power_values(power_data: pd.DataFrame) -> pd.DataFrame:
    interpolated_data = power_data.copy()
    interpolated_data["missing_value_count"] = interpolated_data[NUMERIC_POWER_COLUMNS].isna().sum(axis=1)

    interpolated_data[NUMERIC_POWER_COLUMNS] = interpolated_data[NUMERIC_POWER_COLUMNS].interpolate(
        method="linear",
        limit_direction="both",
    )
    return interpolated_data
