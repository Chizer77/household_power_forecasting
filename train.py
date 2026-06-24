import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from datasets.sequence_dataset import load_sequence_data, prepare_sequence_data
from evaluation.metrics import mae, mse, rmse, summarize_metrics
from evaluation.plots import plot_all_test_predictions, plot_prediction_curve
from models.lstm import LSTMForecaster
from models.transformer import TransformerForecaster
from utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a forecasting model from config.")
    parser.add_argument("--config", type=Path, required=True, help="Config file path.")
    parser.add_argument("--model", choices=["lstm", "transformer"], required=True, help="Model type.")
    parser.add_argument("--rebuild-windows", action="store_true", help="Rebuild windows before training.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if config["model"] != args.model:
        raise ValueError(f"Config model {config['model']} does not match {args.model}.")

    window_dir = PROJECT_DIR / config["window_dir"]
    if args.rebuild_windows or not (window_dir / "train.npz").exists() or not (window_dir / "val.npz").exists():
        data_bundle = prepare_sequence_data(config, PROJECT_DIR)
    else:
        data_bundle = load_sequence_data(config, PROJECT_DIR)

    output_dir = PROJECT_DIR / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    run_seeds = _sample_run_seeds(config)
    run_metrics = []
    for run_index, run_seed in enumerate(run_seeds, start=1):
        run_dir = output_dir / f"run_{run_index}"
        run_dir.mkdir(parents=True, exist_ok=True)
        _set_seed(run_seed, config.get("deterministic", True))
        run_metrics.append(_train_one_run(config, args.model, data_bundle, run_dir, run_index, run_seed))

    summary = summarize_metrics(run_metrics)
    summary["runs"] = run_metrics
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


def _train_one_run(
    config: dict,
    model_type: str,
    data_bundle: dict,
    run_dir: Path,
    run_index: int,
    run_seed: int,
) -> dict:
    _log_run_start(config, run_index, run_dir, run_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(data_bundle["train"], batch_size=config["batch_size"], shuffle=False)
    val_loader = DataLoader(data_bundle["val"], batch_size=config["batch_size"], shuffle=False)
    test_loader = DataLoader(data_bundle["test"], batch_size=config["batch_size"], shuffle=False)
    model = _build_model(config, model_type, data_bundle["feature_dim"]).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    logger = _create_tensorboard_logger(config, run_dir)
    early_stopping = _create_early_stopping(config)
    best_epoch = 0
    best_val_loss = float("inf")
    best_checkpoint = None
    last_epoch = 0
    last_val_loss = float("inf")
    last_checkpoint = None

    for epoch in range(1, config["epochs"] + 1):
        train_loss = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = _evaluate_loss(model, val_loader, criterion, device)
        _log_epoch(config, logger, epoch, train_loss, val_loss)
        last_epoch = epoch
        last_val_loss = val_loss
        last_checkpoint = {
            "model_state": copy.deepcopy(model.state_dict()),
            "config": config,
            "feature_dim": data_bundle["feature_dim"],
            "epoch": epoch,
            "seed": run_seed,
            "val_loss": val_loss,
            "selection": "last",
        }

        if val_loss < best_val_loss:
            best_epoch = epoch
            best_val_loss = val_loss
            best_checkpoint = {
                "model_state": copy.deepcopy(model.state_dict()),
                "config": config,
                "feature_dim": data_bundle["feature_dim"],
                "epoch": epoch,
                "seed": run_seed,
                "val_loss": val_loss,
                "selection": "best_val",
            }

        if _should_stop_early(early_stopping, val_loss):
            _log_early_stop(config, epoch, best_epoch, best_val_loss)
            break

    selected_checkpoint = best_checkpoint if early_stopping["enabled"] else last_checkpoint
    selected_epoch = best_epoch if early_stopping["enabled"] else last_epoch
    selected_val_loss = best_val_loss if early_stopping["enabled"] else last_val_loss
    selected_strategy = "best_val" if early_stopping["enabled"] else "last"

    if selected_checkpoint is None:
        raise RuntimeError("Training finished without producing a checkpoint.")

    model.load_state_dict(selected_checkpoint["model_state"])
    torch.save(selected_checkpoint, run_dir / "checkpoint.pt")

    prediction, target = _predict(model, test_loader, device)
    prediction = data_bundle["scalers"].inverse_target(prediction)
    target = data_bundle["scalers"].inverse_target(target)
    np.savez_compressed(run_dir / "predictions.npz", prediction=prediction, target=target)
    plot_prediction_curve(prediction[0], target[0], run_dir / "prediction_curve_first_window.png")
    plot_all_test_predictions(prediction, target, run_dir / "prediction_curve_all_test.png")

    metrics = {
        "seed": run_seed,
        "mse": mse(prediction, target),
        "rmse": rmse(prediction, target),
        "mae": mae(prediction, target),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "selected_epoch": selected_epoch,
        "selected_val_loss": selected_val_loss,
        "selection": selected_strategy,
    }
    if logger is not None:
        logger.add_scalar("metric/mse", metrics["mse"], 0)
        logger.add_scalar("metric/rmse", metrics["rmse"], 0)
        logger.add_scalar("metric/mae", metrics["mae"], 0)
        logger.close()
    return metrics


def _train_one_epoch(
    model,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(features), targets)
        loss.backward()
        optimizer.step()
        batch_size = features.size(0)
        loss_sum += float(loss.item()) * batch_size
        sample_count += batch_size
    return loss_sum / sample_count


def _sample_run_seeds(config: dict) -> list[int]:
    seeds = [int(seed) for seed in config.get("seeds", [config.get("seed", 42)])]
    if len(seeds) < config["runs"]:
        raise ValueError("The seeds list must contain at least as many values as runs.")
    return random.Random(42).sample(seeds, config["runs"])


def _build_model(config: dict, model_type: str, feature_dim: int):
    if model_type == "lstm":
        return LSTMForecaster(
            feature_dim=feature_dim,
            output_len=config["output_len"],
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
        )
    return TransformerForecaster(
        feature_dim=feature_dim,
        output_len=config["output_len"],
        d_model=config["d_model"],
        nhead=config["nhead"],
        num_layers=config["num_layers"],
        dim_feedforward=config["dim_feedforward"],
        dropout=config["dropout"],
    )


def _predict(model, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for features, batch_targets in loader:
            predictions.append(model(features.to(device)).cpu().numpy())
            targets.append(batch_targets.numpy())
    return np.concatenate(predictions, axis=0), np.concatenate(targets, axis=0)


def _evaluate_loss(model, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device)
            targets = targets.to(device)
            batch_size = features.size(0)
            loss_sum += float(criterion(model(features), targets).item()) * batch_size
            sample_count += batch_size
    return loss_sum / sample_count


def _create_tensorboard_logger(config: dict, run_dir: Path):
    logging_config = config.get("logging", {})
    if not logging_config.get("tensorboard", False):
        return None

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise RuntimeError("TensorBoard logging is enabled, but tensorboard is not installed.") from exc

    return SummaryWriter(log_dir=str(run_dir / "tensorboard"))


def _log_run_start(config: dict, run_index: int, run_dir: Path, run_seed: int) -> None:
    if not config.get("logging", {}).get("console", True):
        return

    print(
        f"\n=== start run {run_index}/{config['runs']} | "
        f"{config['model']} {config['task_name']} | seed={run_seed} | output={run_dir} ===",
        flush=True,
    )


def _log_epoch(config: dict, logger, epoch: int, train_loss: float, val_loss: float) -> None:
    logging_config = config.get("logging", {})
    log_interval = logging_config.get("log_interval", 1)
    if epoch % log_interval != 0:
        return

    if logging_config.get("console", True):
        print(
            f"epoch {epoch:03d}/{config['epochs']} | "
            f"train_loss={train_loss:.6f} | val_loss={val_loss:.6f}",
            flush=True,
        )

    if logger is not None:
        logger.add_scalar("loss/train", train_loss, epoch)
        logger.add_scalar("loss/val", val_loss, epoch)


def _create_early_stopping(config: dict) -> dict:
    early_stopping = config.get("early_stopping", {})
    return {
        "enabled": early_stopping.get("enabled", False),
        "patience": early_stopping.get("patience", 10),
        "min_delta": early_stopping.get("min_delta", 0.0),
        "monitor": early_stopping.get("monitor", "val_loss"),
        "best": float("inf"),
        "wait": 0,
    }


def _should_stop_early(state: dict, val_loss: float) -> bool:
    if not state["enabled"]:
        return False

    if state["monitor"] != "val_loss":
        raise ValueError("Only val_loss early stopping is currently supported.")

    if val_loss < state["best"] - state["min_delta"]:
        state["best"] = val_loss
        state["wait"] = 0
        return False

    state["wait"] += 1
    return state["wait"] >= state["patience"]


def _log_early_stop(config: dict, epoch: int, best_epoch: int, best_val_loss: float) -> None:
    if not config.get("logging", {}).get("console", True):
        return

    print(
        f"early stopping at epoch {epoch:03d} | "
        f"best_epoch={best_epoch:03d} | best_val_loss={best_val_loss:.6f}",
        flush=True,
    )


def _set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.cuda.is_available():
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)


if __name__ == "__main__":
    main()
