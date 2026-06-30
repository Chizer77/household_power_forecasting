import argparse
import copy
import json
import os
import queue
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Manager
from pathlib import Path

import numpy as np

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from datasets.sequence_dataset import load_sequence_data, prepare_sequence_data
from evaluation.metrics import mae, mse, rmse, summarize_metrics
from evaluation.plots import plot_all_test_predictions
from models.improved import WaveletSeasonalPriorCrossAttentionNetwork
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
        prepare_sequence_data(config, PROJECT_DIR)

    output_dir = PROJECT_DIR / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    run_metrics = _train_runs(config, args.model, output_dir)

    summary = summarize_metrics(run_metrics)
    summary["runs"] = run_metrics
    (output_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def _train_runs(config: dict, model_type: str, output_dir: Path) -> list[dict]:
    run_specs = [
        (run_index, run_seed, output_dir / f"run_{run_index}")
        for run_index, run_seed in enumerate(_sample_run_seeds(config), start=1)
    ]
    max_workers = min(int(config.get("parallel_runs", len(run_specs))), len(run_specs))
    print(f"parallel training enabled | runs={len(run_specs)} | workers={max_workers}", flush=True)
    with Manager() as manager:
        progress_queue = manager.Queue()
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(_train_run_worker, config, model_type, run_dir, run_index, run_seed, progress_queue)
                for run_index, run_seed, run_dir in run_specs
            ]
            run_metrics = _collect_parallel_runs(futures, run_specs, progress_queue, config)
    return sorted(run_metrics, key=lambda item: item["run_index"])


def _train_run_worker(
    config: dict,
    model_type: str,
    run_dir: Path,
    run_index: int,
    run_seed: int,
    progress_queue,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    _set_seed(run_seed, config.get("deterministic", True))
    data_bundle = load_sequence_data(config, PROJECT_DIR)
    metrics = _train_one_run(config, model_type, data_bundle, run_dir, run_index, run_seed, progress_queue)
    return {"run_index": run_index, **metrics}


def _train_one_run(
    config: dict,
    model_type: str,
    data_bundle: dict,
    run_dir: Path,
    run_index: int,
    run_seed: int,
    progress_queue,
) -> dict:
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
        _log_epoch(config, logger, epoch, train_loss, val_loss, run_index, run_seed, progress_queue)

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

        can_select_checkpoint = epoch >= early_stopping["min_epochs"]
        if can_select_checkpoint and monitor_score < best_monitor_score:
            best_epoch = epoch
            best_val_loss = val_loss
            best_monitor_score = monitor_score
            best_checkpoint = {
                **checkpoint_metadata,
                "model_state": copy.deepcopy(model.state_dict()),
            }

        if _should_stop_early(early_stopping, monitor_score, epoch):
            _log_early_stop(epoch, best_epoch, best_val_loss, run_index, run_seed, progress_queue)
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
    prediction, target = _predict(
        model,
        test_loader,
        data_bundle["scalers"],
        data_bundle["target_feature_index"],
        device,
        config.get("target_mode", "residual"),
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
        (
            features,
            targets,
            future_features,
            wavelet_features,
            seasonal_features,
        ) = _unpack_batch(batch)
        features = features.to(device)
        targets = targets.to(device)
        future_features = future_features.to(device)
        wavelet_features = wavelet_features.to(device) if wavelet_features is not None else None
        seasonal_features = seasonal_features.to(device) if seasonal_features is not None else None
        optimizer.zero_grad()
        predictions = _forward_model(
            model,
            features,
            future_features,
            wavelet_features,
            seasonal_features,
        )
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
        return WaveletSeasonalPriorCrossAttentionNetwork(
            feature_columns=config["feature_columns"],
            power_columns=config["power_columns"],
            weather_columns=config["weather_columns"],
            history_calendar_columns=config["history_calendar_columns"],
            wavelet_dim=data_bundle["wavelet_dim"],
            future_feature_dim=data_bundle["future_feature_dim"],
            input_len=config["input_len"],
            output_len=config["output_len"],
            target_feature_index=data_bundle["target_feature_index"],
            d_model=config["d_model"],
            nhead=config.get("nhead", 4),
            dim_feedforward=config["dim_feedforward"],
            dropout=config["dropout"],
            moving_average_kernel=config["moving_average_kernel"],
            attention_weight=config["attention_weight"],
            trend_weight=config["trend_weight"],
            seasonal_prior_weight=config.get("seasonal_prior_weight", 0.0),
            use_wavelet_features=config.get("use_wavelet_features", False),
            use_seasonal_prior=config.get("use_seasonal_prior", False),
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
    target_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions = []
    targets = []
    with torch.no_grad():
        for batch in loader:
            (
                features,
                scaled_targets,
                future_features,
                wavelet_features,
                seasonal_features,
            ) = _unpack_batch(batch)
            features_device = features.to(device)
            future_features_device = future_features.to(device)
            wavelet_features_device = wavelet_features.to(device) if wavelet_features is not None else None
            seasonal_features_device = seasonal_features.to(device) if seasonal_features is not None else None
            scaled_prediction = _forward_model(
                model,
                features_device,
                future_features_device,
                wavelet_features_device,
                seasonal_features_device,
            ).cpu().numpy()
            prediction = scalers.inverse_targets(scaled_prediction)
            target = scalers.inverse_targets(scaled_targets.numpy())
            if target_mode == "residual":
                previous_target_values = scalers.inverse_feature_column(
                    features[:, -1, target_feature_index].numpy(),
                    target_feature_index,
                )
                prediction = prediction + previous_target_values[:, None]
                target = target + previous_target_values[:, None]
            elif target_mode != "direct":
                raise ValueError(f"Unsupported target_mode: {target_mode}")
            predictions.append(prediction)
            targets.append(target)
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
            (
                features,
                scaled_targets,
                future_features,
                wavelet_features,
                seasonal_features,
            ) = _unpack_batch(batch)
            features_device = features.to(device)
            targets_device = scaled_targets.to(device)
            future_features_device = future_features.to(device)
            wavelet_features_device = wavelet_features.to(device) if wavelet_features is not None else None
            seasonal_features_device = seasonal_features.to(device) if seasonal_features is not None else None
            batch_size = features_device.size(0)
            scaled_prediction = _forward_model(
                model,
                features_device,
                future_features_device,
                wavelet_features_device,
                seasonal_features_device,
            )
            loss_sum += float(criterion(scaled_prediction, targets_device).item()) * batch_size
            sample_count += batch_size

            prediction = data_bundle["scalers"].inverse_targets(scaled_prediction.cpu().numpy())
            target = data_bundle["scalers"].inverse_targets(scaled_targets.numpy())
            target_mode = config.get("target_mode", "residual")
            if target_mode == "residual":
                previous_target_values = data_bundle["scalers"].inverse_feature_column(
                    features[:, -1, data_bundle["target_feature_index"]].numpy(),
                    data_bundle["target_feature_index"],
                )
                prediction = prediction + previous_target_values[:, None]
                target = target + previous_target_values[:, None]
            elif target_mode != "direct":
                raise ValueError(f"Unsupported target_mode: {target_mode}")
            predictions.append(prediction)
            targets_original_scale.append(target)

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


def _unpack_batch(
    batch,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    if len(batch) == 3:
        features, targets, future_features = batch
        return features, targets, future_features, None, None
    if len(batch) == 4:
        features, targets, future_features, optional_features = batch
        return features, targets, future_features, optional_features, None
    if len(batch) == 5:
        features, targets, future_features, wavelet_features, seasonal_features = batch
        return features, targets, future_features, wavelet_features, seasonal_features
    raise ValueError(f"Expected a batch with 3, 4, or 5 items, got {len(batch)}.")


def _forward_model(
    model,
    features: torch.Tensor,
    future_features: torch.Tensor,
    wavelet_features: torch.Tensor | None,
    seasonal_features: torch.Tensor | None,
) -> torch.Tensor:
    if isinstance(model, WaveletSeasonalPriorCrossAttentionNetwork):
        return model(
            features,
            future_features,
            wavelet_features,
            seasonal_features,
        )
    return model(features, future_features)


def _create_loss(config: dict) -> nn.Module:
    loss_name = config.get("loss", "mse").lower()
    if loss_name == "mse":
        return nn.MSELoss()
    if loss_name == "smooth_l1":
        return nn.SmoothL1Loss(beta=float(config.get("smooth_l1_beta", 0.5)))
    raise ValueError(f"Unsupported loss: {loss_name}")


def _collect_parallel_runs(futures: list, run_specs: list[tuple[int, int, Path]], progress_queue, config: dict) -> list[dict]:
    progress_bars = _create_progress_bars(run_specs, config)
    finished_futures = set()
    run_metrics = []

    try:
        while len(finished_futures) < len(futures):
            _drain_progress_queue(progress_queue, progress_bars)
            for future in futures:
                if future in finished_futures or not future.done():
                    continue
                finished_futures.add(future)
                run_metrics.append(future.result())
            if len(finished_futures) < len(futures):
                try:
                    event = progress_queue.get(timeout=0.2)
                    _handle_progress_event(event, progress_bars)
                except queue.Empty:
                    pass
        _drain_progress_queue(progress_queue, progress_bars)
    finally:
        for progress_bar in progress_bars.values():
            progress_bar.close()
    return run_metrics


def _create_progress_bars(run_specs: list[tuple[int, int, Path]], config: dict) -> dict[int, object]:
    progress_bars = {}
    total_runs = len(run_specs)
    for position, (run_index, run_seed, _run_dir) in enumerate(run_specs):
        progress_bars[run_index] = tqdm(
            total=config["epochs"],
            position=position,
            desc=f"run {run_index}/{total_runs} seed={run_seed}",
            leave=True,
            dynamic_ncols=True,
        )
    return progress_bars


def _drain_progress_queue(progress_queue, progress_bars: dict[int, object]) -> None:
    while True:
        try:
            event = progress_queue.get_nowait()
        except queue.Empty:
            return
        _handle_progress_event(event, progress_bars)


def _handle_progress_event(event: dict, progress_bars: dict[int, object]) -> None:
    event_type = event["type"]
    run_index = event["run_index"]
    if event_type == "epoch":
        progress_bar = progress_bars[run_index]
        progress_bar.update(event["epoch"] - progress_bar.n)
        progress_bar.set_postfix(train=f"{event['train_loss']:.4f}", val=f"{event['val_loss']:.4f}")
        return

    if event_type == "early_stop":
        progress_bars[run_index].write(
            f"[run {run_index} seed={event['seed']}] early stopping at epoch {event['epoch']:03d} | "
            f"best_epoch={event['best_epoch']:03d} | best_val_loss={event['best_val_loss']:.6f}"
        )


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

    if epoch < state["min_epochs"]:
        return False

    if monitor_score < state["best"] - state["min_delta"]:
        state["best"] = monitor_score
        state["wait"] = 0
        return False

    state["wait"] += 1
    return state["wait"] >= state["patience"]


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


def _log_epoch(
    config: dict,
    logger,
    epoch: int,
    train_loss: float,
    val_loss: float,
    run_index: int,
    run_seed: int,
    progress_queue,
) -> None:
    logging_config = config.get("logging", {})
    log_interval = logging_config.get("log_interval", 1)
    if epoch % log_interval != 0:
        return

    progress_queue.put(
        {
            "type": "epoch",
            "run_index": run_index,
            "seed": run_seed,
            "epoch": epoch,
            "epochs": config["epochs"],
            "train_loss": train_loss,
            "val_loss": val_loss,
        }
    )

    if logger is not None:
        logger.add_scalar("loss/train", train_loss, epoch)
        logger.add_scalar("loss/val", val_loss, epoch)


def _log_early_stop(
    epoch: int,
    best_epoch: int,
    best_val_loss: float,
    run_index: int,
    run_seed: int,
    progress_queue,
) -> None:
    progress_queue.put(
        {
            "type": "early_stop",
            "run_index": run_index,
            "seed": run_seed,
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        }
    )


if __name__ == "__main__":
    main()
