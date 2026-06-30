import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Wavelet Seasonal Prior Cross-Attention Network.")
    parser.add_argument("--config", type=Path, required=True, help="Improved model config path.")
    parser.add_argument("--rebuild-windows", action="store_true", help="Rebuild windows before training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    command = [
        sys.executable,
        str(Path(__file__).resolve().parents[1] / "train.py"),
        "--config",
        str(args.config),
        "--model",
        "improved",
    ]
    if args.rebuild_windows:
        command.append("--rebuild-windows")
    raise SystemExit(subprocess.call(command))


if __name__ == "__main__":
    main()
