import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from scripts.paths import DAILY_POWER_PATH, RAW_POWER_PATH
from preprocessing.power_daily import build_daily_power


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build daily household power features.")
    parser.add_argument("--input", type=Path, default=RAW_POWER_PATH, help="Raw power text file.")
    parser.add_argument("--output", type=Path, default=DAILY_POWER_PATH, help="Output daily CSV file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    daily_power = build_daily_power(args.input, args.output)
    print(f"Wrote {len(daily_power)} rows to {args.output}")


if __name__ == "__main__":
    main()
