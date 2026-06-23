import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from preprocessing.weather_monthly import build_monthly_weather
from scripts.paths import MONTHLY_WEATHER_PATH, RAW_WEATHER_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build all-station monthly average weather features.")
    parser.add_argument("--input", type=Path, default=RAW_WEATHER_PATH, help="Raw weather CSV file.")
    parser.add_argument(
        "--output",
        type=Path,
        default=MONTHLY_WEATHER_PATH,
        help="Output monthly weather CSV file.",
    )
    parser.add_argument("--start-month", default="2006-12", help="Inclusive start month, YYYY-MM.")
    parser.add_argument("--end-month", default="2010-11", help="Inclusive end month, YYYY-MM.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    monthly_weather = build_monthly_weather(
        args.input,
        args.output,
        start_month=args.start_month,
        end_month=args.end_month,
    )
    print(f"Wrote {len(monthly_weather)} rows to {args.output}")


if __name__ == "__main__":
    main()

