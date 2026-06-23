from pathlib import Path

import pandas as pd


WEATHER_COLUMNS = [
    "NUM_POSTE",
    "AAAAMM",
    "RR",
    "NBJRR1",
    "NBJRR5",
    "NBJRR10",
    "NBJBROU",
]

INTERPOLATED_WEATHER_COLUMNS = ["RR", "NBJRR1", "NBJRR5", "NBJRR10"]
WEATHER_RENAME_MAP = {
    "RR": "rr",
    "NBJRR1": "rain_days_ge_1mm",
    "NBJRR5": "rain_days_ge_5mm",
    "NBJRR10": "rain_days_ge_10mm",
    "NBJBROU": "fog_days",
}


def build_monthly_weather(
    input_path: Path,
    output_path: Path,
    start_month: str = "2006-12",
    end_month: str = "2010-11",
) -> pd.DataFrame:
    """Build all-station monthly average weather features."""
    weather_data = _load_weather_data(input_path)
    weather_data = _filter_period(weather_data, start_month, end_month)
    monthly_weather = _build_all_station_monthly_average(weather_data, start_month, end_month)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    monthly_weather.to_csv(output_path, index=False)
    return monthly_weather


def _load_weather_data(input_path: Path) -> pd.DataFrame:
    weather_data = pd.read_csv(
        input_path,
        sep=";",
        usecols=WEATHER_COLUMNS,
        dtype={"NUM_POSTE": "string"},
        na_values=[""],
        low_memory=False,
    )
    weather_data["month"] = pd.to_datetime(
        weather_data["AAAAMM"].astype(str),
        format="%Y%m",
        errors="coerce",
    )

    for column_name in [*INTERPOLATED_WEATHER_COLUMNS, "NBJBROU"]:
        weather_data[column_name] = pd.to_numeric(weather_data[column_name], errors="coerce")

    return weather_data


def _filter_period(weather_data: pd.DataFrame, start_month: str, end_month: str) -> pd.DataFrame:
    return weather_data[
        weather_data["month"].between(
            pd.Timestamp(start_month),
            pd.Timestamp(end_month),
            inclusive="both",
        )
    ].copy()


def _build_all_station_monthly_average(
    weather_data: pd.DataFrame,
    start_month: str,
    end_month: str,
) -> pd.DataFrame:
    months = pd.date_range(start=pd.Timestamp(start_month), end=pd.Timestamp(end_month), freq="MS")
    station_ids = weather_data["NUM_POSTE"].dropna().drop_duplicates()
    station_month_grid = pd.MultiIndex.from_product(
        [station_ids, months],
        names=["NUM_POSTE", "month"],
    ).to_frame(index=False)

    station_month_weather = station_month_grid.merge(
        weather_data[["NUM_POSTE", "month", *INTERPOLATED_WEATHER_COLUMNS, "NBJBROU"]],
        on=["NUM_POSTE", "month"],
        how="left",
    ).sort_values(["NUM_POSTE", "month"])

    station_month_weather[INTERPOLATED_WEATHER_COLUMNS] = station_month_weather.groupby(
        "NUM_POSTE",
        group_keys=False,
    )[INTERPOLATED_WEATHER_COLUMNS].apply(_interpolate_station_weather)

    # 降水类字段补齐后按所有站点平均；雾天缺失过多，只对已有值站点平均。
    monthly_average = (
        station_month_weather.groupby("month", as_index=False)
        .agg(
            RR=("RR", "mean"),
            NBJRR1=("NBJRR1", "mean"),
            NBJRR5=("NBJRR5", "mean"),
            NBJRR10=("NBJRR10", "mean"),
            NBJBROU=("NBJBROU", "mean"),
        )
        .rename(columns=WEATHER_RENAME_MAP)
    )

    monthly_average["rr"] = monthly_average["rr"] / 10
    return monthly_average.sort_values("month")


def _interpolate_station_weather(station_weather: pd.DataFrame) -> pd.DataFrame:
    return station_weather.interpolate(method="linear", limit_direction="both")

