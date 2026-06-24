import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from datasets.sequence_dataset import prepare_sequence_data
from utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build shared sequence windows for forecasting models.")
    parser.add_argument("--config", type=Path, required=True, help="Model config path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    result = prepare_sequence_data(config, PROJECT_DIR)
    print(f"Wrote windows to {result['window_dir']}")
    print(f"Feature dim: {result['feature_dim']}")
    print(f"Train windows: {len(result['train'])}")
    print(f"Val windows: {len(result['val'])}")
    print(f"Test windows: {len(result['test'])}")


if __name__ == "__main__":
    main()
