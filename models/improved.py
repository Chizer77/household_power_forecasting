import torch
from torch import nn
from torch.nn import functional as F


class WaveletSeasonalPriorCrossAttentionNetwork(nn.Module):
    def __init__(
        self,
        feature_columns: list[str],
        power_columns: list[str],
        weather_columns: list[str],
        history_calendar_columns: list[str],
        wavelet_dim: int,
        future_feature_dim: int,
        input_len: int,
        output_len: int,
        target_feature_index: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float,
        moving_average_kernel: int,
        attention_weight: float,
        trend_weight: float,
        seasonal_prior_weight: float,
        use_wavelet_features: bool = True,
        use_seasonal_prior: bool = False,
    ) -> None:
        super().__init__()
        if moving_average_kernel < 3:
            raise ValueError("moving_average_kernel must be at least 3.")
        _validate_columns(feature_columns, power_columns, weather_columns, history_calendar_columns)

        self.target_feature_index = target_feature_index
        self.moving_average_kernel = moving_average_kernel
        self.attention_weight = attention_weight
        self.trend_weight = trend_weight
        self.seasonal_prior_weight = seasonal_prior_weight
        self.use_trend_component = trend_weight > 0.0
        self.use_wavelet_features = use_wavelet_features
        self.use_seasonal_prior = use_seasonal_prior and seasonal_prior_weight > 0.0
        self.power_indices = _column_indices(feature_columns, power_columns)
        self.weather_indices = _column_indices(feature_columns, weather_columns)
        self.calendar_indices = _column_indices(feature_columns, history_calendar_columns)

        self.trend_head = nn.Linear(input_len, output_len) if self.use_trend_component else None
        if self.use_wavelet_features and wavelet_dim <= 0:
            raise ValueError("use_wavelet_features=True requires wavelet_dim > 0.")
        self.wavelet_sequence_branch = (
            nn.Sequential(
                nn.Linear(wavelet_dim, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
            )
            if self.use_wavelet_features
            else None
        )
        self.power_sequence_branch = nn.Linear(len(power_columns), d_model)
        self.weather_sequence_branch = nn.Linear(len(weather_columns), d_model)
        self.calendar_sequence_branch = nn.Linear(len(history_calendar_columns), d_model)
        memory_branch_count = 4 if self.use_wavelet_features else 3
        self.history_memory_fusion = nn.Sequential(
            nn.LayerNorm(d_model * memory_branch_count),
            nn.Linear(d_model * memory_branch_count, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.future_projection = nn.Sequential(
            nn.Linear(future_feature_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.future_to_history_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, 1),
        )

    def forward(
        self,
        inputs: torch.Tensor,
        future_features: torch.Tensor,
        wavelet_features: torch.Tensor | None = None,
        seasonal_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_wavelet_features and wavelet_features is None:
            raise ValueError("WaveletSeasonalPriorCrossAttentionNetwork requires wavelet_features.")
        if self.use_seasonal_prior and seasonal_features is None:
            raise ValueError("use_seasonal_prior=True requires seasonal_features.")

        target_history = inputs[:, :, self.target_feature_index]
        power_history = _select_columns(inputs, self.power_indices)
        weather_history = _select_columns(inputs, self.weather_indices)
        calendar_history = _select_columns(inputs, self.calendar_indices)

        memory_branches = [
            self.power_sequence_branch(power_history),
            self.weather_sequence_branch(weather_history),
            self.calendar_sequence_branch(calendar_history),
        ]
        if self.use_wavelet_features:
            memory_branches.append(self.wavelet_sequence_branch(wavelet_features))
        history_memory = self.history_memory_fusion(torch.cat(memory_branches, dim=-1))
        future_state = self.future_projection(future_features)
        attention_context, _ = self.future_to_history_attention(
            query=future_state,
            key=history_memory,
            value=history_memory,
            need_weights=False,
        )
        attention_state = self.attention_norm(future_state + attention_context)
        attention_prediction = self.attention_head(attention_state).squeeze(-1)
        prediction = self.attention_weight * attention_prediction
        if self.use_trend_component:
            trend_history = self._moving_average(target_history)
            prediction = prediction + self.trend_weight * self.trend_head(trend_history)
        if self.use_seasonal_prior:
            prediction = prediction + self.seasonal_prior_weight * seasonal_features

        return prediction

    def _moving_average(self, values: torch.Tensor) -> torch.Tensor:
        padding = self.moving_average_kernel // 2
        padded_values = F.pad(values.unsqueeze(1), (padding, padding), mode="replicate")
        averaged_values = F.avg_pool1d(
            padded_values,
            kernel_size=self.moving_average_kernel,
            stride=1,
        ).squeeze(1)
        return averaged_values[:, : values.size(1)]


def _validate_columns(
    feature_columns: list[str],
    power_columns: list[str],
    weather_columns: list[str],
    history_calendar_columns: list[str],
) -> None:
    grouped_columns = [*power_columns, *weather_columns, *history_calendar_columns]
    missing_columns = [column for column in grouped_columns if column not in feature_columns]
    if missing_columns:
        raise ValueError(f"Missing feature columns for improved model: {missing_columns}")


def _column_indices(feature_columns: list[str], selected_columns: list[str]) -> list[int]:
    return [feature_columns.index(column) for column in selected_columns]


def _select_columns(values: torch.Tensor, indices: list[int]) -> torch.Tensor:
    return values[:, :, indices]
