import numpy as np


def mse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((prediction - target) ** 2))


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(mse(prediction, target)))


def mae(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(prediction - target)))


def summarize_metrics(metrics: list[dict]) -> dict:
    mse_values = np.array([item["mse"] for item in metrics], dtype=float)
    rmse_values = np.array([item["rmse"] for item in metrics], dtype=float)
    mae_values = np.array([item["mae"] for item in metrics], dtype=float)
    return {
        "mse_mean": float(mse_values.mean()),
        "mse_std": float(mse_values.std(ddof=0)),
        "rmse_mean": float(rmse_values.mean()),
        "rmse_std": float(rmse_values.std(ddof=0)),
        "mae_mean": float(mae_values.mean()),
        "mae_std": float(mae_values.std(ddof=0)),
    }
