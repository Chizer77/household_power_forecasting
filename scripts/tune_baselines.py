import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np


PROJECT_DIR = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = PROJECT_DIR / "train.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune LSTM/Transformer baseline hyperparameters with Optuna.")
    parser.add_argument("--model", choices=["lstm", "transformer"], required=True)
    parser.add_argument("--task", choices=["short", "long"], required=True)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--python", default=sys.executable, help="Python executable used to run train.py.")
    parser.add_argument("--method", choices=["auto", "optuna", "random"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_config_path = PROJECT_DIR / "configs" / f"{args.model}_{args.task}.yaml"
    base_config = _load_json(base_config_path)
    tune_root = PROJECT_DIR / "outputs" / "tuning" / f"{args.model}_{args.task}_optuna"
    config_root = PROJECT_DIR / "configs" / "_tuning"
    config_root.mkdir(parents=True, exist_ok=True)
    tune_root.mkdir(parents=True, exist_ok=True)

    if args.method in {"auto", "optuna"}:
        try:
            import optuna
        except ImportError:
            if args.method == "optuna":
                raise RuntimeError("Optuna is not installed. Please install it manually before running tuning.")
        else:
            _run_optuna(args, base_config, config_root, tune_root, optuna)
            return

    _run_random_search(args, base_config, config_root, tune_root)


def _run_optuna(args: argparse.Namespace, base_config: dict, config_root: Path, tune_root: Path, optuna) -> None:
    def objective(trial) -> float:
        config = json.loads(json.dumps(base_config))
        _apply_common_trial(config, trial, args.task)
        if args.model == "lstm":
            _apply_lstm_trial(config, trial, args.task)
        else:
            _apply_transformer_trial(config, trial, args.task)

        config["runs"] = 1
        config["output_dir"] = str(
            Path("outputs") / "tuning" / f"{args.model}_{args.task}_optuna" / f"trial_{trial.number:03d}"
        )
        config_path = config_root / f"{args.model}_{args.task}_trial_{trial.number:03d}.yaml"
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

        command = [
            args.python,
            str(TRAIN_SCRIPT),
            "--config",
            str(config_path),
            "--model",
            args.model,
        ]
        subprocess.run(command, cwd=PROJECT_DIR, check=True)
        metrics = _load_json(PROJECT_DIR / config["output_dir"] / "metrics_summary.json")
        score = float(metrics["mae_mean"])
        trial.set_user_attr("mse", float(metrics["mse_mean"]))
        trial.set_user_attr("rmse", float(metrics["rmse_mean"]))
        return score

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=args.trials, timeout=args.timeout)
    summary_path = tune_root / "optuna_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "best_value": study.best_value,
                "best_params": study.best_params,
                "best_trial": study.best_trial.number,
                "trials": [
                    {
                        "number": trial.number,
                        "value": trial.value,
                        "params": trial.params,
                        "user_attrs": trial.user_attrs,
                    }
                    for trial in study.trials
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best MAE: {study.best_value:.6f}")
    print(json.dumps(study.best_params, ensure_ascii=False, indent=2))


def _run_random_search(args: argparse.Namespace, base_config: dict, config_root: Path, tune_root: Path) -> None:
    sampler = random.Random(42)
    trials = []
    for trial_number in range(args.trials):
        config = json.loads(json.dumps(base_config))
        params = _sample_random_params(config, args.model, args.task, sampler)
        config["runs"] = 1
        config["output_dir"] = str(
            Path("outputs") / "tuning" / f"{args.model}_{args.task}_random" / f"trial_{trial_number:03d}"
        )
        config_path = config_root / f"{args.model}_{args.task}_random_trial_{trial_number:03d}.yaml"
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        command = [
            args.python,
            str(TRAIN_SCRIPT),
            "--config",
            str(config_path),
            "--model",
            args.model,
        ]
        subprocess.run(command, cwd=PROJECT_DIR, check=True)
        metrics = _load_json(PROJECT_DIR / config["output_dir"] / "metrics_summary.json")
        trial_result = {
            "number": trial_number,
            "params": params,
            "mse": float(metrics["mse_mean"]),
            "rmse": float(metrics["rmse_mean"]),
            "mae": float(metrics["mae_mean"]),
        }
        trials.append(trial_result)
        print(json.dumps(trial_result, ensure_ascii=False, indent=2), flush=True)

    best_trial = min(trials, key=lambda item: item["mae"])
    summary_path = tune_root.parent / f"{args.model}_{args.task}_random" / "random_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps({"best_trial": best_trial, "trials": trials}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("Best random-search trial:")
    print(json.dumps(best_trial, ensure_ascii=False, indent=2))


def _sample_random_params(config: dict, model: str, task: str, sampler: random.Random) -> dict:
    params = {
        "learning_rate": _sample_log_uniform(sampler, 8e-5, 4e-4),
        "dropout": sampler.choice([0.03, 0.05, 0.08, 0.1, 0.15, 0.2]),
        "batch_size": sampler.choice([16, 32]),
        "epochs": sampler.choice([120, 160, 200] if task == "short" else [180, 240, 300]),
    }
    config.update(params)
    if model == "lstm":
        model_params = {
            "hidden_size": sampler.choice([128, 192, 256]),
            "num_layers": sampler.choice([1, 2]),
            "head_type": sampler.choice(["direct", "decoder"]),
        }
    else:
        d_model = sampler.choice([64, 96, 128])
        nhead_candidates = [head for head in [4, 8] if d_model % head == 0]
        model_params = {
            "d_model": d_model,
            "nhead": sampler.choice(nhead_candidates),
            "num_layers": sampler.choice([1, 2, 3]),
            "dim_feedforward": sampler.choice([d_model * 2, d_model * 4]),
            "use_position_encoding": sampler.choice([True, False]),
        }
    if task == "short":
        model_params["loss"] = sampler.choice(["mse", "smooth_l1"])
        model_params["smooth_l1_beta"] = sampler.choice([0.5, 1.0])
    config.update(model_params)
    return {**params, **model_params}


def _sample_log_uniform(sampler: random.Random, low: float, high: float) -> float:
    log_low = np.log(low)
    log_high = np.log(high)
    return float(np.exp(sampler.uniform(log_low, log_high)))


def _apply_common_trial(config: dict, trial, task: str) -> None:
    # 公共训练协议固定在正式配置附近，只调训练稳定性相关的小范围参数。
    config["learning_rate"] = trial.suggest_float("learning_rate", 8e-5, 4e-4, log=True)
    config["dropout"] = trial.suggest_float("dropout", 0.03, 0.2)
    config["batch_size"] = trial.suggest_categorical("batch_size", [16, 32])
    if task == "short":
        config["epochs"] = trial.suggest_categorical("epochs", [120, 160, 200])
    else:
        config["epochs"] = trial.suggest_categorical("epochs", [180, 240, 300])


def _apply_lstm_trial(config: dict, trial, task: str) -> None:
    config["hidden_size"] = trial.suggest_categorical("hidden_size", [128, 192, 256])
    config["num_layers"] = trial.suggest_categorical("num_layers", [1, 2])
    config["head_type"] = trial.suggest_categorical("head_type", ["direct", "decoder"])
    if task == "short":
        config["loss"] = trial.suggest_categorical("loss", ["mse", "smooth_l1"])
        config["smooth_l1_beta"] = trial.suggest_categorical("smooth_l1_beta", [0.5, 1.0])


def _apply_transformer_trial(config: dict, trial, task: str) -> None:
    d_model = trial.suggest_categorical("d_model", [64, 96, 128])
    config["d_model"] = d_model
    config["nhead"] = trial.suggest_categorical("nhead", [4, 8])
    if d_model % config["nhead"] != 0:
        raise RuntimeError("Invalid Transformer setting: d_model must be divisible by nhead.")
    config["num_layers"] = trial.suggest_categorical("num_layers", [1, 2, 3])
    config["dim_feedforward"] = trial.suggest_categorical("dim_feedforward", [d_model * 2, d_model * 4])
    config["use_position_encoding"] = trial.suggest_categorical("use_position_encoding", [True, False])
    if task == "short":
        config["loss"] = trial.suggest_categorical("loss", ["mse", "smooth_l1"])
        config["smooth_l1_beta"] = trial.suggest_categorical("smooth_l1_beta", [0.5, 1.0])


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


if __name__ == "__main__":
    main()
