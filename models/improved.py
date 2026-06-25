import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        positions = torch.arange(max_len).unsqueeze(1)
        div_terms = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(positions * div_terms)
        encoding[:, 1::2] = torch.cos(positions * div_terms)
        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.encoding[:, : inputs.size(1)]


class WaveletDualMemoryForecaster(nn.Module):
    def __init__(
        self,
        feature_columns: list[str],
        power_columns: list[str],
        weather_columns: list[str],
        history_calendar_columns: list[str],
        wavelet_dim: int,
        future_feature_dim: int,
        output_len: int,
        d_model: int,
        nhead: int,
        lstm_layers: int,
        spectral_layers: int,
        decoder_layers: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.power_indices = _column_indices(feature_columns, power_columns)
        self.weather_indices = _column_indices(feature_columns, weather_columns)
        self.history_calendar_indices = _column_indices(feature_columns, history_calendar_columns)
        self.output_len = output_len

        lstm_dropout = dropout if lstm_layers > 1 else 0.0
        self.power_encoder = nn.LSTM(
            input_size=len(self.power_indices),
            hidden_size=d_model,
            num_layers=lstm_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.power_norm = nn.LayerNorm(d_model)

        self.wavelet_projection = nn.Linear(wavelet_dim, d_model)
        self.wavelet_position = PositionalEncoding(d_model)
        spectral_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.spectral_encoder = nn.TransformerEncoder(spectral_layer, num_layers=spectral_layers)

        context_dim = len(self.weather_indices) + len(self.history_calendar_indices)
        self.context_projection = nn.Sequential(
            nn.Linear(context_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.fusion_norm = nn.LayerNorm(d_model)

        self.future_projection = nn.Linear(future_feature_dim, d_model)
        self.future_position = PositionalEncoding(d_model, max_len=output_len)
        self.future_queries = nn.Parameter(torch.zeros(1, output_len, d_model))

        self.spectral_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dynamic_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.decoder_blocks = nn.ModuleList(
            [
                DualMemoryDecoderBlock(d_model, nhead, dim_feedforward, dropout)
                for _ in range(max(0, decoder_layers - 1))
            ]
        )
        self.spectral_norm = nn.LayerNorm(d_model)
        self.dynamic_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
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
    ) -> torch.Tensor:
        if wavelet_features is None:
            raise ValueError("WaveletDualMemoryForecaster requires wavelet_features.")

        power_inputs = inputs[:, :, self.power_indices]
        dynamic_memory, _ = self.power_encoder(power_inputs)
        dynamic_memory = self.power_norm(dynamic_memory)

        spectral_memory = self.wavelet_projection(wavelet_features)
        spectral_memory = self.spectral_encoder(self.wavelet_position(spectral_memory))

        context_inputs = torch.cat(
            [inputs[:, :, self.weather_indices], inputs[:, :, self.history_calendar_indices]],
            dim=-1,
        )
        context_gate = self.context_projection(context_inputs)
        fused_memory = self.fusion_norm(context_gate * dynamic_memory + (1.0 - context_gate) * spectral_memory)

        future_queries = self.future_projection(future_features)
        future_queries = future_queries + self.future_queries.expand(inputs.size(0), -1, -1)
        decoded = self.future_position(future_queries)

        spectral_decoded, _ = self.spectral_attention(decoded, spectral_memory, spectral_memory, need_weights=False)
        decoded = self.spectral_norm(decoded + spectral_decoded)
        dynamic_decoded, _ = self.dynamic_attention(decoded, fused_memory, fused_memory, need_weights=False)
        decoded = self.dynamic_norm(decoded + dynamic_decoded)

        for block in self.decoder_blocks:
            decoded = block(decoded, spectral_memory, fused_memory)

        return self.head(decoded).squeeze(-1)


class DualMemoryDecoderBlock(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float) -> None:
        super().__init__()
        self.spectral_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.dynamic_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.spectral_norm = nn.LayerNorm(d_model)
        self.dynamic_norm = nn.LayerNorm(d_model)
        self.feed_forward_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        decoded: torch.Tensor,
        spectral_memory: torch.Tensor,
        dynamic_memory: torch.Tensor,
    ) -> torch.Tensor:
        spectral_context, _ = self.spectral_attention(decoded, spectral_memory, spectral_memory, need_weights=False)
        decoded = self.spectral_norm(decoded + spectral_context)
        dynamic_context, _ = self.dynamic_attention(decoded, dynamic_memory, dynamic_memory, need_weights=False)
        decoded = self.dynamic_norm(decoded + dynamic_context)
        return self.feed_forward_norm(decoded + self.feed_forward(decoded))


def _column_indices(feature_columns: list[str], selected_columns: list[str]) -> list[int]:
    missing_columns = [column for column in selected_columns if column not in feature_columns]
    if missing_columns:
        raise ValueError(f"Missing feature columns for improved model: {missing_columns}")
    return [feature_columns.index(column) for column in selected_columns]


class WaveletAugmentedTransformer(nn.Module):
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
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        linear_skip: bool,
    ) -> None:
        super().__init__()
        self.output_len = output_len
        self.target_feature_index = target_feature_index
        self.linear_skip = linear_skip
        self.input_projection = nn.Linear(feature_dim + wavelet_dim, d_model)
        self.future_projection = nn.Linear(future_feature_dim, d_model)
        self.history_position = PositionalEncoding(d_model)
        self.future_position = PositionalEncoding(d_model, max_len=output_len)
        self.future_queries = nn.Parameter(torch.zeros(1, output_len, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cross_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.decoder_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, 1),
        )
        if linear_skip:
            self.linear_head = nn.Linear(input_len, output_len)

    def forward(
        self,
        inputs: torch.Tensor,
        future_features: torch.Tensor,
        wavelet_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if wavelet_features is None:
            raise ValueError("WaveletAugmentedTransformer requires wavelet_features.")

        history_inputs = torch.cat([inputs, wavelet_features], dim=-1)
        memory = self.encoder(self.history_position(self.input_projection(history_inputs)))
        future_queries = self.future_projection(future_features)
        future_queries = future_queries + self.future_queries.expand(inputs.size(0), -1, -1)
        future_queries = self.future_position(future_queries)
        decoded_steps, _ = self.cross_attention(future_queries, memory, memory, need_weights=False)
        decoded_steps = self.decoder_norm(decoded_steps + future_queries)
        nonlinear_prediction = self.head(decoded_steps).squeeze(-1)
        if not self.linear_skip:
            return nonlinear_prediction
        target_history = inputs[:, :, self.target_feature_index]
        return nonlinear_prediction + self.linear_head(target_history)
