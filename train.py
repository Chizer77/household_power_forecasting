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
from models.lstm import LSTMForecaster
from models.improved import WaveletAugmentedTransformer, WaveletDualMemoryForecaster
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
    model = _build_model(config, model_type, data_bundle).to(device)
    criterion = _create_loss(config)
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
        val_loss = _evaluate_loss(model, val_loader, criterion, device)
        monitor_score = _evaluate_monitor_score(model, val_loader, criterion, data_bundle, device, config)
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
            "monitor": early_stopping["monitor"],
            "monitor_score": monitor_score,
            "selection": "last",
        }

        if monitor_score < best_monitor_score:
            best_epoch = epoch
            best_val_loss = val_loss
            best_monitor_score = monitor_score
            best_checkpoint = {
                "model_state": copy.deepcopy(model.state_dict()),
                "config": config,
                "feature_dim": data_bundle["feature_dim"],
                "epoch": epoch,
                "seed": run_seed,
                "val_loss": val_loss,
                "monitor": early_stopping["monitor"],
                "monitor_score": monitor_score,
                "selection": "best_val",
            }

        if _should_stop_early(early_stopping, monitor_score, epoch):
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

    prediction, target = _predict(
        model,
        test_loader,
        data_bundle["scalers"],
        data_bundle["target_feature_index"],
        device,
    )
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
        features, targets, future_features, wavelet_features = _unpack_batch(batch)
        features = features.to(device)
        targets = targets.to(device)
        future_features = future_features.to(device)
        wavelet_features = wavelet_features.to(device) if wavelet_features is not None else None
        optimizer.zero_grad()
        loss = criterion(model(features, future_features, wavelet_features), targets)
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


def _build_model(config: dict, model_type: str, data_bundle: dict):
    if model_type == "lstm":
        return LSTMForecaster(
            feature_dim=data_bundle["feature_dim"],
            future_feature_dim=data_bundle["future_feature_dim"],
            output_len=config["output_len"],
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
            head_type=config.get("head_type", "direct"),
        )
    if model_type == "improved":
        if config.get("improved_arch", "dual_memory") == "wavelet_augmented_transformer":
            return WaveletAugmentedTransformer(
                feature_dim=data_bundle["feature_dim"],
                wavelet_dim=data_bundle["wavelet_dim"],
                future_feature_dim=data_bundle["future_feature_dim"],
                input_len=config["input_len"],
                output_len=config["output_len"],
                target_feature_index=data_bundle["target_feature_index"],
                d_model=config["d_model"],
                nhead=config["nhead"],
                num_layers=config["num_layers"],
                dim_feedforward=config["dim_feedforward"],
                dropout=config["dropout"],
                linear_skip=config.get("linear_skip", True),
            )
        return WaveletDualMemoryForecaster(
            feature_columns=config["feature_columns"],
            power_columns=config["power_columns"],
            weather_columns=config["weather_columns"],
            history_calendar_columns=config["history_calendar_columns"],
            wavelet_dim=data_bundle["wavelet_dim"],
            future_feature_dim=data_bundle["future_feature_dim"],
            output_len=config["output_len"],
            d_model=config["d_model"],
            nhead=config["nhead"],
            lstm_layers=config["lstm_layers"],
            spectral_layers=config["spectral_layers"],
            decoder_layers=config["decoder_layers"],
            dim_feedforward=config["dim_feedforward"],
            dropout=config["dropout"],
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
        use_position_encoding=config.get("use_position_encoding", True),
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
            features, scaled_residual_targets, future_features, wavelet_features = _unpack_batch(batch)
            features_device = features.to(device)
            future_features_device = future_features.to(device)
            wavelet_features_device = wavelet_features.to(device) if wavelet_features is not None else None
            scaled_residual_prediction = model(
                features_device,
                future_features_device,
                wavelet_features_device,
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


def _evaluate_loss(model, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    with torch.no_grad():
        for batch in loader:
            features, targets, future_features, wavelet_features = _unpack_batch(batch)
            features = features.to(device)
            targets = targets.to(device)
            future_features = future_features.to(device)
            wavelet_features = wavelet_features.to(device) if wavelet_features is not None else None
            batch_size = features.size(0)
            loss_sum += float(criterion(model(features, future_features, wavelet_features), targets).item()) * batch_size
            sample_count += batch_size
    return loss_sum / sample_count


def _evaluate_monitor_score(
    model,
    loader: DataLoader,
    criterion: nn.Module,
    data_bundle: dict,
    device: torch.device,
    config: dict,
) -> float:
    monitor = config.get("early_stopping", {}).get("monitor", "val_mae")
    if monitor == "val_loss":
        return _evaluate_loss(model, loader, criterion, device)

    prediction, target = _predict(
        model,
        loader,
        data_bundle["scalers"],
        data_bundle["target_feature_index"],
        device,
    )
    if monitor == "val_mae":
        return mae(prediction, target)
    if monitor == "val_mse":
        return mse(prediction, target)
    raise ValueError(f"Unsupported early stopping monitor: {monitor}")


def _unpack_batch(batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if len(batch) == 3:
        features, targets, future_features = batch
        return features, targets, future_features, None
    if len(batch) == 4:
        features, targets, future_features, wavelet_features = batch
        return features, targets, future_features, wavelet_features
    raise ValueError(f"Unexpected batch size: {len(batch)}")


def _create_loss(config: dict) -> nn.Module:
    loss_name = config.get("loss", "mse").lower()
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name == "smooth_l1":
        return nn.SmoothL1Loss(beta=float(config.get("smooth_l1_beta", 0.5)))
    if loss_name == "mae":
        return nn.L1Loss()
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
