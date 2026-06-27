from pathlib import Path
import sys

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from evaluation.metrics import mae, mse
from evaluation.plots import _summarize_overlapping_windows


def main() -> None:
    prediction_paths = sorted((PROJECT_DIR / "outputs").glob("*/long/run_*/predictions.npz"))
    prediction_paths += sorted((PROJECT_DIR / "outputs").glob("*/short/run_*/predictions.npz"))
    print("path,raw_mse,raw_mae,curve_mse,curve_mae,corr,bias,pred_std/true_std")
    for path in prediction_paths:
        data = np.load(path)
        prediction = data["prediction"]
        target = data["target"]
        summary = _summarize_overlapping_windows(prediction, target)
        curve_prediction = summary["prediction_median"]
        curve_target = summary["target"]
        correlation = float(np.corrcoef(curve_prediction, curve_target)[0, 1])
        bias = float(np.mean(curve_prediction - curve_target))
        std_ratio = float(np.std(curve_prediction) / np.std(curve_target))
        print(
            ",".join(
                [
                    str(path.relative_to(PROJECT_DIR)),
                    f"{mse(prediction, target):.3f}",
                    f"{mae(prediction, target):.3f}",
                    f"{mse(curve_prediction, curve_target):.3f}",
                    f"{mae(curve_prediction, curve_target):.3f}",
                    f"{correlation:.3f}",
                    f"{bias:.3f}",
                    f"{std_ratio:.3f}",
                ]
            )
        )


if __name__ == "__main__":
    main()
