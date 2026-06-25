import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from evaluation.metrics import mae, mse, rmse
from evaluation.plots import plot_all_test_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved prediction arrays.")
    parser.add_argument("--predictions", type=Path, required=True, help="predictions.npz file.")
    parser.add_argument("--output", type=Path, required=True, help="Output metrics JSON file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prediction_data = np.load(args.predictions)
    prediction = prediction_data["prediction"]
    target = prediction_data["target"]
    metrics = {"mse": mse(prediction, target), "rmse": rmse(prediction, target), "mae": mae(prediction, target)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_all_test_predictions(prediction, target, args.output.with_suffix(".png"))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
