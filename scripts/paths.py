from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_DIR / "data"

RAW_POWER_PATH = DATA_ROOT / "household_power_consumption.txt"
RAW_WEATHER_PATH = DATA_ROOT / "MENSQ_01_previous-1950-2024.csv"

PROCESSED_DATA_DIR = PROJECT_DIR / "data" / "processed"
DAILY_POWER_PATH = PROCESSED_DATA_DIR / "daily_power.csv"
MONTHLY_WEATHER_PATH = PROCESSED_DATA_DIR / "monthly_weather.csv"
DAILY_MERGED_PATH = PROCESSED_DATA_DIR / "daily_merged.csv"
WINDOW_DATA_DIR = PROCESSED_DATA_DIR / "windows"
OUTPUT_DIR = PROJECT_DIR / "outputs"
