import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from preprocessing.daily_merge import build_daily_merged
from scripts.paths import (
    DAILY_MERGED_PATH,
    DAILY_POWER_PATH,
    MONTHLY_WEATHER_PATH,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build merged daily modeling table.")
    parser.add_argument("--power", type=Path, default=DAILY_POWER_PATH, help="Daily power CSV file.")
    parser.add_argument(
        "--weather",
        type=Path,
        default=MONTHLY_WEATHER_PATH,
        help="Selected monthly weather CSV file.",
    )
    parser.add_argument("--output", type=Path, default=DAILY_MERGED_PATH, help="Output merged CSV file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merged_data = build_daily_merged(args.power, args.weather, args.output)
    print(f"Wrote {len(merged_data)} rows to {args.output}")


if __name__ == "__main__":
    main()
