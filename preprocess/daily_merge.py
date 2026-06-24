import math
from pathlib import Path

import pandas as pd


def build_daily_merged(
    daily_power_path: Path,
    monthly_weather_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Merge daily power, monthly weather, and calendar features."""
    daily_power = pd.read_csv(daily_power_path, parse_dates=["date"])
    monthly_weather = pd.read_csv(monthly_weather_path, parse_dates=["month"])

    daily_power["month_start"] = daily_power["date"].dt.to_period("M").dt.to_timestamp()
    merged_data = daily_power.merge(
        monthly_weather,
        left_on="month_start",
        right_on="month",
        how="left",
        validate="many_to_one",
    )

    merged_data = _add_calendar_features(merged_data)
    merged_data = merged_data.drop(columns=["month_start", "month"])
    merged_data = merged_data.sort_values("date")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged_data.to_csv(output_path, index=False)
    return merged_data


def _add_calendar_features(data: pd.DataFrame) -> pd.DataFrame:
    enriched_data = data.copy()
    day_of_year = enriched_data["date"].dt.dayofyear
    month_number = enriched_data["date"].dt.month
    days_in_year = enriched_data["date"].dt.is_leap_year.map({True: 366, False: 365})

    enriched_data["day_of_week"] = enriched_data["date"].dt.dayofweek
    enriched_data["is_weekend"] = enriched_data["day_of_week"].isin([5, 6]).astype(int)
    enriched_data["month"] = month_number
    enriched_data["day_of_year"] = day_of_year

    enriched_data["sin_day_of_year"] = (2 * math.pi * day_of_year / days_in_year).map(math.sin)
    enriched_data["cos_day_of_year"] = (2 * math.pi * day_of_year / days_in_year).map(math.cos)
    enriched_data["sin_month"] = (2 * math.pi * month_number / 12).map(math.sin)
    enriched_data["cos_month"] = (2 * math.pi * month_number / 12).map(math.cos)

    return enriched_data
