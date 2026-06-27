import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from utils.config import load_config


MODE_NAMES = ["approximation", "detail_1", "detail_2", "detail_3"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot one sampled improved-model wavelet window.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_DIR / "configs" / "improved_short.yaml",
        help="Improved model config path.",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="train", help="Window split to sample.")
    parser.add_argument("--index", type=int, default=None, help="Explicit window index. Random if omitted.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed used when index is omitted.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "figures" / "wavelet_modes_preview.png",
        help="Output figure path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if config["model"] != "improved":
        raise ValueError("Wavelet preview requires an improved model config.")

    window_dir = PROJECT_DIR / config["window_dir"]
    window_path = window_dir / f"{args.split}.npz"
    if not window_path.exists():
        raise FileNotFoundError(f"Missing window file: {window_path}")

    data = np.load(window_path)
    if "wavelet" not in data.files:
        raise ValueError(f"No wavelet array found in {window_path}. Rebuild improved windows first.")

    wavelet_windows = data["wavelet"]
    sample_index = _choose_index(len(wavelet_windows), args.index, args.seed)
    modes = _inverse_wavelet_scale(wavelet_windows[sample_index], window_dir)
    _plot_modes(modes, sample_index, args.split, args.output)
    print(json.dumps({"output": str(args.output), "split": args.split, "index": sample_index}, indent=2))


def _choose_index(window_count: int, index: int | None, seed: int) -> int:
    if window_count <= 0:
        raise ValueError("No windows available.")
    if index is not None:
        if not 0 <= index < window_count:
            raise ValueError(f"Index {index} out of range [0, {window_count - 1}].")
        return index
    return int(np.random.default_rng(seed).integers(0, window_count))


def _inverse_wavelet_scale(modes: np.ndarray, window_dir: Path) -> np.ndarray:
    scaler_path = window_dir / "wavelet_scaler.pkl"
    if not scaler_path.exists():
        return modes

    scaler = joblib.load(scaler_path)
    return scaler.inverse_transform(modes)


def _plot_modes(modes: np.ndarray, sample_index: int, split: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    steps = np.arange(modes.shape[0])
    figure, axes = plt.subplots(len(MODE_NAMES), 1, figsize=(12, 8), sharex=True)

    for mode_index, axis in enumerate(axes):
        axis.plot(steps, modes[:, mode_index], linewidth=1.3)
        axis.set_ylabel(MODE_NAMES[mode_index])
        axis.grid(True, alpha=0.28)

    axes[-1].set_xlabel("input day index")
    figure.suptitle(f"Wavelet modes preview | split={split} | window_index={sample_index}")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
