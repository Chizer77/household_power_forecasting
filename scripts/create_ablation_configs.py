import json
from copy import deepcopy
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_DIR / "configs"

ABLATIONS = {
    "without_wavelet": {
        "use_wavelet_features": False,
    },
    "without_seasonal_prior": {
        "use_seasonal_prior": False,
        "seasonal_prior_weight": 0.0,
    },
    "without_trend": {
        "trend_weight": 0.0,
    },
}

WEIGHT_KEYS = [
    "attention_weight",
    "trend_weight",
    "seasonal_prior_weight",
]


def main() -> None:
    for task_name in ["short", "long"]:
        base_config = _read_json(CONFIG_DIR / f"improved_{task_name}.yaml")
        for ablation_name, updates in ABLATIONS.items():
            ablation_config = deepcopy(base_config)
            ablation_config.update(updates)
            _normalize_weights(ablation_config)
            ablation_config["window_dir"] = f"data/processed/windows/ablations/{task_name}_{ablation_name}"
            ablation_config["output_dir"] = f"outputs/ablations/{task_name}_{ablation_name}"
            _write_json(CONFIG_DIR / f"ablation_{task_name}_{ablation_name}.yaml", ablation_config)


def _normalize_weights(config: dict) -> None:
    weight_sum = sum(float(config[key]) for key in WEIGHT_KEYS)
    if weight_sum <= 0:
        raise ValueError("At least one output weight must be positive.")
    for key in WEIGHT_KEYS:
        config[key] = round(float(config[key]) / weight_sum, 6)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
