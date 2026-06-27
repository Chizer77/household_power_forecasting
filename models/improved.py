import torch
from torch import nn
from torch.nn import functional as F


class WaveletSeasonalPriorTransformer(nn.Module):
    def __init__(
        self,
        feature_dim: int,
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
        attention_correction_weight: float,
        seasonal_skip_weight: float,
    ) -> None:
        super().__init__()
        if moving_average_kernel < 3:
            raise ValueError("moving_average_kernel must be at least 3.")
        self.target_feature_index = target_feature_index
        self.moving_average_kernel = moving_average_kernel
        self.attention_correction_weight = attention_correction_weight
        self.seasonal_skip_weight = seasonal_skip_weight

        history_dim = feature_dim + wavelet_dim
        self.trend_head = nn.Linear(input_len, output_len)
        self.seasonal_head = nn.Linear(input_len, output_len)
        self.history_summary = nn.Sequential(
            nn.Linear(history_dim * 3, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.LayerNorm(d_model),
        )
        self.future_projection = nn.Sequential(
            nn.Linear(future_feature_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.history_projection = nn.Linear(history_dim, d_model)
        self.future_to_history_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention_head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, 1),
        )
        self.component_gate = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 2),
            nn.Sigmoid(),
        )
        self.seasonal_gate = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
            nn.Sigmoid(),
        )
        self.correction_head = nn.Sequential(
            nn.LayerNorm(d_model),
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
        if wavelet_features is None:
            raise ValueError("WaveletSeasonalPriorTransformer requires wavelet_features.")
        if seasonal_features is None and self.seasonal_skip_weight > 0.0:
            raise ValueError("seasonal_skip_weight > 0 requires seasonal_features.")

        target_history = inputs[:, :, self.target_feature_index]
        trend_history = self._moving_average(target_history)
        seasonal_history = target_history - trend_history
        trend_forecast = self.trend_head(trend_history)
        seasonal_forecast = self.seasonal_head(seasonal_history)

        history = torch.cat([inputs, wavelet_features], dim=-1)
        summary = torch.cat(
            [
                history[:, -1, :],
                history.mean(dim=1),
                history.std(dim=1, unbiased=False),
            ],
            dim=-1,
        )
        context = self.history_summary(summary)
        future_state = self.future_projection(future_features) + context.unsqueeze(1)
        gates = self.component_gate(future_state)
        correction = self.correction_head(future_state).squeeze(-1)
        prediction = gates[..., 0] * trend_forecast + gates[..., 1] * seasonal_forecast + correction

        history_memory = self.history_projection(history)
        attention_context, _ = self.future_to_history_attention(
            future_state,
            history_memory,
            history_memory,
            need_weights=False,
        )
        attention_context = self.attention_norm(future_state + attention_context)
        attention_prediction = self.attention_head(attention_context).squeeze(-1)
        prediction = prediction + self.attention_correction_weight * attention_prediction

        if self.seasonal_skip_weight > 0.0:
            seasonal_gate = self.seasonal_gate(future_state).squeeze(-1)
            prediction = prediction + self.seasonal_skip_weight * seasonal_gate * seasonal_features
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
