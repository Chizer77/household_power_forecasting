# Household Power Forecasting: LSTM, Transformer, and Wavelet Seasonal Prior Cross-Attention.

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![TensorBoard](https://img.shields.io/badge/TensorBoard-enabled-FF6F00?logo=tensorflow&logoColor=white)
![Task](https://img.shields.io/badge/Task-time--series--forecasting-2563EB)

⚡️ A course project for daily household power forecasting. Given 90 days of historical power, weather, and calendar features, the system predicts the next 90 or 365 days of `global_active_power`.

## 📦 Project Layout

```text
household_power_forecasting/
├── configs/                 # model, split, training, and ablation configs
├── datasets/                # scalers, window building, and PyTorch datasets
├── evaluation/              # metrics and prediction-curve plotting
├── models/                  # LSTM, Transformer, and improved model
├── preprocess/              # raw-to-daily preprocessing pipeline
├── scripts/                 # CLI scripts, batch runners, plotting, diagnostics
├── utils/                   # shared config utilities
├── train.py                 # unified training entrypoint
└── requirements.txt
```

## 🧠 Models

| Model | Summary |
| --- | --- |
| `lstm` | Two-layer encoder-decoder LSTM. Future calendar features drive the decoder and produce direct multi-step forecasts. |
| `transformer` | Historical encoder memory plus future-calendar cross-attention queries. |
| `improved` | Wavelet Seasonal Prior Cross-Attention Network with grouped history branches, wavelet modes, low-frequency trend, and day-of-year prior. |

The improved model combines:

```text
prediction =
  attention_weight      * cross_attention_forecast
+ trend_weight          * trend_forecast
+ seasonal_prior_weight * day_of_year_prior
```

> [!NOTE]
> Wavelet features are computed per input window. Only historical input values are decomposed; future targets are never used to build wavelet modes.



## 🚀 Quick Start

Installation

```bash
pip install -r requirements.txt
```

Build daily features:

```bash
python scripts/build_daily_power.py
python scripts/build_monthly_weather.py
python scripts/build_daily_merged.py
```

Train one model:

```bash
python train.py --model improved --config configs/improved_short.yaml --rebuild-windows
```

Run all main models:

```bash
scripts/run_all_models.bat
```

Run ablations:

```bash
scripts/run_ablations.bat
```

Open TensorBoard:

```bash
tensorboard --logdir outputs
```

> [!TIP]
> `--rebuild-windows` is useful after editing configs or preprocessing outputs. Without it, `train.py` reuses existing window files when available.

## ⌨️ Commands

| Command | Description |
| --- | --- |
| `python scripts/build_daily_power.py` | Build daily household power features. |
| `python scripts/build_monthly_weather.py` | Build all-station monthly weather features. |
| `python scripts/build_daily_merged.py` | Merge power, weather, and calendar features. |
| `python scripts/build_windows.py --config configs/improved_short.yaml` | Build sequence windows for one config. |
| `python train.py --model lstm --config configs/lstm_short.yaml --rebuild-windows` | Train the LSTM baseline. |
| `python train.py --model transformer --config configs/transformer_short.yaml --rebuild-windows` | Train the Transformer baseline. |
| `python train.py --model improved --config configs/improved_short.yaml --rebuild-windows` | Train the improved model. |
| `scripts/run_lstm.bat` | Train LSTM short and long tasks. |
| `scripts/run_transformer.bat` | Train Transformer short and long tasks. |
| `scripts/run_improved.bat` | Train improved short and long tasks. |
| `scripts/run_ablations.bat` | Run improved-model ablations. |

## 📊 Main Results

Metrics are computed after inverse scaling on the real kWh scale. Values are reported as mean ± std over 5 runs.

| Horizon | Model | MSE ↓ | RMSE ↓ | MAE ↓ |
| --- | --- | ---: | ---: | ---: |
| 90 days | LSTM | 35.72 ± 4.21 | 5.97 ± 0.34 | 4.46 ± 0.23 |
| 90 days | Transformer | 35.86 ± 0.69 | 5.99 ± 0.06 | 4.58 ± 0.05 |
| 90 days | Ours | **28.72 ± 0.71** | **5.36 ± 0.07** | **4.08 ± 0.07** |
| 365 days | LSTM | 52.84 ± 2.03 | 7.27 ± 0.14 | 5.29 ± 0.07 |
| 365 days | Transformer | 46.25 ± 1.18 | 6.80 ± 0.09 | 5.20 ± 0.08 |
| 365 days | Ours | **40.89 ± 0.68** | **6.39 ± 0.05** | **4.84 ± 0.04** |

## 🧪 Ablation Study

| Horizon | Variant | MSE ↓ | RMSE ↓ | MAE ↓ |
| --- | --- | ---: | ---: | ---: |
| 90 days | Full model | **28.72 ± 0.71** | **5.36 ± 0.07** | **4.08 ± 0.07** |
| 90 days | No wavelet features | 30.77 ± 1.56 | 5.55 ± 0.14 | 4.21 ± 0.15 |
| 90 days | No low-frequency trend | 30.11 ± 1.31 | 5.49 ± 0.12 | 4.21 ± 0.12 |
| 90 days | No seasonal prior | 30.83 ± 1.03 | 5.55 ± 0.09 | 4.22 ± 0.10 |
| 365 days | Full model | **40.89 ± 0.68** | **6.39 ± 0.05** | **4.84 ± 0.04** |
| 365 days | No wavelet features | 40.95 ± 0.88 | 6.40 ± 0.07 | 4.85 ± 0.05 |
| 365 days | No low-frequency trend | 43.47 ± 0.33 | 6.59 ± 0.03 | 4.91 ± 0.06 |
| 365 days | No seasonal prior | 43.33 ± 0.67 | 6.58 ± 0.05 | 4.99 ± 0.05 |

Short-horizon forecasting benefits most from wavelet modes, while long-horizon forecasting relies more on the low-frequency trend and day-of-year prior.

## 📚 Data Sources

- `household_power_consumption.txt`: [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption), DOI: [10.24432/C58K54](https://doi.org/10.24432/C58K54).
- `MENSQ_01_previous-1950-2024.csv`: [Météo-France monthly basic climatological data](https://www.data.gouv.fr/fr/datasets/donnees-climatologiques-de-base-mensuelles/).
