import torch
from torch import nn


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        future_feature_dim: int,
        output_len: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.output_len = output_len
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.future_projection = nn.Linear(future_feature_dim, hidden_size)
        self.decoder = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.step_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(
        self,
        inputs: torch.Tensor,
        future_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if future_features is None:
            raise ValueError("future_features is required by LSTMForecaster.")
        if future_features.size(1) != self.output_len:
            raise ValueError(
                f"Expected {self.output_len} future steps, got {future_features.size(1)}."
            )

        _, encoder_state = self.encoder(inputs)
        decoder_inputs = self.future_projection(future_features)
        decoder_outputs, _ = self.decoder(decoder_inputs, encoder_state)
        return self.step_head(decoder_outputs).squeeze(-1)
