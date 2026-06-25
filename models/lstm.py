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
        head_type: str = "direct",
    ) -> None:
        super().__init__()
        if head_type not in {"direct", "decoder"}:
            raise ValueError(f"Unsupported LSTM head_type: {head_type}")

        self.head_type = head_type
        self.output_len = output_len
        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.encoder = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=lstm_dropout,
            batch_first=True,
        )
        self.direct_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_len),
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
        wavelet_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, encoder_state = self.encoder(inputs)
        hidden_state, _ = encoder_state
        if self.head_type == "direct":
            return self.direct_head(hidden_state[-1])

        if future_features is None:
            raise ValueError("future_features is required when LSTM uses a decoder head.")

        # decoder 逐步接收未来日历特征，避免只用最后隐藏状态一次性直出长序列。
        decoder_inputs = self.future_projection(future_features)
        decoder_outputs, _ = self.decoder(decoder_inputs, encoder_state)
        return self.step_head(decoder_outputs).squeeze(-1)
