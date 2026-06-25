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


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        future_feature_dim: int,
        output_len: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
        use_position_encoding: bool = True,
    ) -> None:
        super().__init__()
        self.output_len = output_len
        self.use_position_encoding = use_position_encoding
        self.input_projection = nn.Linear(feature_dim, d_model)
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
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        inputs: torch.Tensor,
        future_features: torch.Tensor,
        wavelet_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        history_states = self.input_projection(inputs)
        if self.use_position_encoding:
            # 同一开关控制历史与未来位置编码，保证 short/long 架构一致。
            history_states = self.history_position(history_states)
        memory = self.encoder(history_states)
        future_queries = self.future_projection(future_features)
        future_queries = future_queries + self.future_queries.expand(inputs.size(0), -1, -1)
        if self.use_position_encoding:
            future_queries = self.future_position(future_queries)
        decoded_steps, _ = self.cross_attention(
            query=future_queries,
            key=memory,
            value=memory,
            need_weights=False,
        )
        decoded_steps = self.decoder_norm(decoded_steps + future_queries)
        return self.head(decoded_steps).squeeze(-1)
