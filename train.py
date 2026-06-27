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
from evaluation.plots import plot_all_test_predictions
from models.improved import WaveletSeasonalPriorTransformer
from models.lstm import LSTMForecaster
from models.transformer import TransformerForecaster
from utils.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a forecasting model from config.")
    parser.add_argument("--config", type=Path, required=True, help="Config file path.")
    parser.add_argument("--model", choices=["lstm", "transformer", "improved"], required=True, help="Model type.")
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

    run_metrics = []
    for run_index, run_seed in enumerate(_sample_run_seeds(config), start=1):
        run_dir = output_dir / f"run_{run_index}"
        run_dir.mkdir(parents=True, exist_ok=True)
        _set_seed(run_seed, config.get("deterministic", True))
        run_metrics.append(_train_one_run(config, args.model, data_bundle, run_dir, run_index, run_seed))

    summary = summarize_metrics(run_metrics)
    summary["runs"] = run_metrics
    (output_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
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
    model = _build_model(config, model_type, data_bundle).to(device)
    criterion = _create_loss(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    logger = _create_tensorboard_logger(config, run_dir)
    early_stopping = _create_early_stopping(config)

    best_epoch = 0
    best_val_loss = float("inf")
    best_monitor_score = float("inf")
    best_checkpoint = None
    last_epoch = 0
    last_val_loss = float("inf")
    last_checkpoint = None

    for epoch in range(1, config["epochs"] + 1):
        train_loss = _train_one_epoch(model, train_loader, criterion, optimizer, device)
        validation_metrics = _evaluate_validation(model, val_loader, criterion, data_bundle, device, config)
        val_loss = validation_metrics["val_loss"]
        monitor_score = validation_metrics["monitor_score"]
        _log_epoch(config, logger, epoch, train_loss, val_loss)

        checkpoint_metadata = {
            "config": config,
            "feature_dim": data_bundle["feature_dim"],
            "epoch": epoch,
            "seed": run_seed,
            "val_loss": val_loss,
            "monitor": early_stopping["monitor"],
            "monitor_score": monitor_score,
            "val_mse": validation_metrics["val_mse"],
            "val_mae": validation_metrics["val_mae"],
        }
        last_epoch = epoch
        last_val_loss = val_loss
        last_checkpoint = checkpoint_metadata

        if monitor_score < best_monitor_score:
            best_epoch = epoch
            best_val_loss = val_loss
            best_monitor_score = monitor_score
            best_checkpoint = {
                **checkpoint_metadata,
                "model_state": copy.deepcopy(model.state_dict()),
            }

        if _should_stop_early(early_stopping, monitor_score, epoch):
            _log_early_stop(config, epoch, best_epoch, best_val_loss)
            break

    if last_checkpoint is not None:
        last_checkpoint = {
            **last_checkpoint,
            "model_state": copy.deepcopy(model.state_dict()),
        }

    selected_checkpoint = best_checkpoint if early_stopping["enabled"] else last_checkpoint
    selected_epoch = best_epoch if early_stopping["enabled"] else last_epoch
    selected_val_loss = best_val_loss if early_stopping["enabled"] else last_val_loss
    selected_strategy = "best_val" if early_stopping["enabled"] else "last"

    if selected_checkpoint is None:
        raise RuntimeError("Training finished without producing a checkpoint.")

    model.load_state_dict(selected_checkpoint["model_state"])
    torch.save(selected_checkpoint, run_dir / "checkpoint.pt")
    prediction, target = _predict(model, test_loader, data_bundle["scalers"], data_bundle["target_feature_index"], device)
    np.savez_compressed(run_dir / "predictions.npz", prediction=prediction, target=target)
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
        "monitor": early_stopping["monitor"],
        "best_monitor_score": best_monitor_score,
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
    for batch in loader:
        features, targets, future_features, wavelet_features, seasonal_features = _unpack_batch(batch)
        features = features.to(device)
        targets = targets.to(device)
        future_features = future_features.to(device)
        wavelet_features = wavelet_features.to(device) if wavelet_features is not None else None
        seasonal_features = seasonal_features.to(device) if seasonal_features is not None else None
        optimizer.zero_grad()
        predictions = _forward_model(model, features, future_features, wavelet_features, seasonal_features)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()
        batch_size = features.size(0)
        loss_sum += float(loss.item()) * batch_size
        sample_count += batch_size
    return loss_sum / sample_count


def _build_model(config: dict, model_type: str, data_bundle: dict):
    if model_type == "lstm":
        return LSTMForecaster(
            feature_dim=data_bundle["feature_dim"],
            future_feature_dim=data_bundle["future_feature_dim"],
            output_len=config["output_len"],
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
        )
    if model_type == "improved":
        return WaveletSeasonalPriorTransformer(
            feature_dim=data_bundle["feature_dim"],
            wavelet_dim=data_bundle["wavelet_dim"],
            future_feature_dim=data_bundle["future_feature_dim"],
            input_len=config["input_len"],
            output_len=config["output_len"],
            target_feature_index=data_bundle["target_feature_index"],
            d_model=config["d_model"],
            nhead=config["nhead"],
            dim_feedforward=config["dim_feedforward"],
            dropout=config["dropout"],
            moving_average_kernel=config["moving_average_kernel"],
            attention_correction_weight=config["attention_correction_weight"],
            seasonal_skip_weight=config["seasonal_skip_weight"],
        )
    return TransformerForecaster(
        feature_dim=data_bundle["feature_dim"],
        future_feature_dim=data_bundle["future_feature_dim"],
        output_len=config["output_len"],
        d_model=config["d_model"],
        nhead=config["nhead"],
        num_layers=config["num_layers"],
        dim_feedforward=config["dim_feedforward"],
        dropout=config["dropout"],
    )


def _predict(
    model,
    loader: DataLoader,
    scalers,
    target_feature_index: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for batch in loader:
            features, scaled_residual_targets, future_features, wavelet_features, seasonal_features = _unpack_batch(batch)
            features_device = features.to(device)
            future_features_device = future_features.to(device)
            wavelet_features_device = wavelet_features.to(device) if wavelet_features is not None else None
            seasonal_features_device = seasonal_features.to(device) if seasonal_features is not None else None
            scaled_residual_prediction = _forward_model(
                model,
                features_device,
                future_features_device,
                wavelet_features_device,
                seasonal_features_device,
            ).cpu().numpy()
            residual_prediction = scalers.inverse_residuals(scaled_residual_prediction)
            residual_target = scalers.inverse_residuals(scaled_residual_targets.numpy())
            previous_target_values = scalers.inverse_feature_column(
                features[:, -1, target_feature_index].numpy(),
                target_feature_index,
            )
            predictions.append(residual_prediction + previous_target_values[:, None])
            targets.append(residual_target + previous_target_values[:, None])
    return np.concatenate(predictions, axis=0), np.concatenate(targets, axis=0)


def _evaluate_validation(
    model,
    loader: DataLoader,
    criterion: nn.Module,
    data_bundle: dict,
    device: torch.device,
    config: dict,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    predictions = []
    targets_original_scale = []
    with torch.no_grad():
        for batch in loader:
            features, scaled_residual_targets, future_features, wavelet_features, seasonal_features = _unpack_batch(batch)
            features_device = features.to(device)
            targets_device = scaled_residual_targets.to(device)
            future_features_device = future_features.to(device)
            wavelet_features_device = wavelet_features.to(device) if wavelet_features is not None else None
            seasonal_features_device = seasonal_features.to(device) if seasonal_features is not None else None
            batch_size = features_device.size(0)
            scaled_residual_prediction = _forward_model(
                model,
                features_device,
                future_features_device,
                wavelet_features_device,
                seasonal_features_device,
            )
            loss_sum += float(criterion(scaled_residual_prediction, targets_device).item()) * batch_size
            sample_count += batch_size

            residual_prediction = data_bundle["scalers"].inverse_residuals(scaled_residual_prediction.cpu().numpy())
            residual_target = data_bundle["scalers"].inverse_residuals(scaled_residual_targets.numpy())
            previous_target_values = data_bundle["scalers"].inverse_feature_column(
                features[:, -1, data_bundle["target_feature_index"]].numpy(),
                data_bundle["target_feature_index"],
            )
            predictions.append(residual_prediction + previous_target_values[:, None])
            targets_original_scale.append(residual_target + previous_target_values[:, None])

    val_loss = loss_sum / sample_count
    prediction = np.concatenate(predictions, axis=0)
    target = np.concatenate(targets_original_scale, axis=0)
    val_mae = mae(prediction, target)
    val_mse = mse(prediction, target)
    monitor = config.get("early_stopping", {}).get("monitor", "val_mae")
    if monitor == "val_loss":
        monitor_score = val_loss
    elif monitor == "val_mae":
        monitor_score = val_mae
    elif monitor == "val_mse":
        monitor_score = val_mse
    else:
        raise ValueError(f"Unsupported early stopping monitor: {monitor}")
    return {
        "val_loss": val_loss,
        "val_mae": val_mae,
        "val_mse": val_mse,
        "monitor_score": monitor_score,
    }


def _unpack_batch(batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if len(batch) == 3:
        features, targets, future_features = batch
        return features, targets, future_features, None, None
    if len(batch) == 5:
        features, targets, future_features, wavelet_features, seasonal_features = batch
        return features, targets, future_features, wavelet_features, seasonal_features
    raise ValueError(f"Expected a baseline batch with 3 items or an improved batch with 5 items, got {len(batch)}.")


def _forward_model(
    model,
    features: torch.Tensor,
    future_features: torch.Tensor,
    wavelet_features: torch.Tensor | None,
    seasonal_features: torch.Tensor | None,
) -> torch.Tensor:
    if isinstance(model, WaveletSeasonalPriorTransformer):
        return model(features, future_features, wavelet_features, seasonal_features)
    return model(features, future_features)


def _create_loss(config: dict) -> nn.Module:
    loss_name = config.get("loss", "mse").lower()
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name == "smooth_l1":
        return nn.SmoothL1Loss(beta=float(config.get("smooth_l1_beta", 0.5)))
    raise ValueError(f"Unsupported loss: {loss_name}")


def _create_tensorboard_logger(config: dict, run_dir: Path):
    logging_config = config.get("logging", {})
    if not logging_config.get("tensorboard", False):
        return None

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise RuntimeError("TensorBoard logging is enabled, but tensorboard is not installed.") from exc

    return SummaryWriter(log_dir=str(run_dir / "tensorboard"))


def _create_early_stopping(config: dict) -> dict:
    early_stopping = config.get("early_stopping", {})
    return {
        "enabled": early_stopping.get("enabled", False),
        "patience": early_stopping.get("patience", 10),
        "min_epochs": early_stopping.get("min_epochs", 0),
        "min_delta": early_stopping.get("min_delta", 0.0),
        "monitor": early_stopping.get("monitor", "val_mae"),
        "best": float("inf"),
        "wait": 0,
    }


def _should_stop_early(state: dict, monitor_score: float, epoch: int) -> bool:
    if not state["enabled"]:
        return False

    if state["monitor"] not in {"val_loss", "val_mae", "val_mse"}:
        raise ValueError(f"Unsupported early stopping monitor: {state['monitor']}")

    if monitor_score < state["best"] - state["min_delta"]:
        state["best"] = monitor_score
        state["wait"] = 0
        return False

    state["wait"] += 1
    return epoch >= state["min_epochs"] and state["wait"] >= state["patience"]


def _sample_run_seeds(config: dict) -> list[int]:
    seeds = [int(seed) for seed in config.get("seeds", [config.get("seed", 42)])]
    if len(seeds) < config["runs"]:
        raise ValueError("The seeds list must contain at least as many values as runs.")
    return seeds[: config["runs"]]


def _set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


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


def _log_early_stop(config: dict, epoch: int, best_epoch: int, best_val_loss: float) -> None:
    if not config.get("logging", {}).get("console", True):
        return

    print(
        f"early stopping at epoch {epoch:03d} | "
        f"best_epoch={best_epoch:03d} | best_val_loss={best_val_loss:.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
