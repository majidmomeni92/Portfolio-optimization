import torch
import torch.nn as nn

from portfolio_utils import (
    project_capped_simplex,
    project_capped_simplex_straight_through,
)


MODEL_CONFIG = {
    "d_model": 64,
    "n_heads": 4,
    "num_layers": 2,
    "dim_feedforward": 128,
    "dropout": 0.1,
}


class Time2Vec(nn.Module):
    """Learnable linear and periodic representation of relative time."""

    def __init__(self, output_dim: int):
        super().__init__()
        if output_dim < 2:
            raise ValueError("Time2Vec output_dim must be at least 2.")
        self.linear_weight = nn.Parameter(torch.empty(1))
        self.linear_bias = nn.Parameter(torch.zeros(1))
        self.periodic_weight = nn.Parameter(torch.empty(output_dim - 1))
        self.periodic_bias = nn.Parameter(torch.zeros(output_dim - 1))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.linear_weight, mean=1.0, std=0.02)
        nn.init.normal_(self.periodic_weight, mean=1.0, std=0.02)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        linear = positions * self.linear_weight + self.linear_bias
        periodic = torch.sin(positions * self.periodic_weight + self.periodic_bias)
        return torch.cat([linear, periodic], dim=-1)


class GatedResidualNetwork(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.hidden = nn.Linear(d_model, hidden_dim)
        self.output = nn.Linear(hidden_dim, d_model)
        self.gate = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.activation = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        transformed = self.output(self.dropout(self.activation(self.hidden(x))))
        gated = torch.sigmoid(self.gate(x)) * transformed
        return self.norm(x + self.dropout(gated))


class GatedTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float,
    ):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
        self.grn = GatedResidualNetwork(d_model, dim_feedforward, dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
        return_info: bool = False,
    ):
        attended, attention = self.attention(
            x,
            x,
            x,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        x = self.norm(x + self.dropout(attended))
        x = self.grn(x)
        return x, attention


class PortfolioTransformer(nn.Module):
    """
    Factorized encoder for input (batch, lookback, assets, features).

    A shared temporal encoder learns each asset history, followed by
    cross-asset attention and a shared scoring head.
    """

    def __init__(
        self,
        n_features: int,
        n_assets: int,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_weight: float = 1.0,
        temperature: float = 1.0,
        constraint_method: str = "projection",
    ):
        super().__init__()
        self.n_features = n_features
        self.n_assets = n_assets
        self.d_model = d_model
        self.max_weight = max_weight
        self.temperature = temperature
        self.constraint_method = constraint_method

        self.input_projection = nn.Linear(n_features, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.time2vec = Time2Vec(d_model)
        self.temporal_blocks = nn.ModuleList(
            [
                GatedTransformerBlock(d_model, n_heads, dim_feedforward, dropout)
                for _ in range(num_layers)
            ]
        )
        self.asset_block = GatedTransformerBlock(
            d_model, n_heads, dim_feedforward, dropout
        )
        self.score = nn.Linear(d_model, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.score.weight, gain=0.01)
        nn.init.zeros_(self.score.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
        return_info: bool = False,
    ):
        if x.ndim != 4:
            raise ValueError(
                "Expected input shape (batch, lookback, assets, features)."
            )
        x = torch.nan_to_num(x)
        batch, lookback, assets, _ = x.shape
        if assets != self.n_assets:
            raise ValueError(f"Expected {self.n_assets} assets, got {assets}.")

        embedded = self.input_norm(self.input_projection(x))
        positions = torch.linspace(
            0.0, 1.0, lookback, device=x.device, dtype=x.dtype
        ).view(1, lookback, 1)
        time_embedding = self.time2vec(positions).view(1, lookback, 1, -1)
        embedded = embedded + time_embedding

        # Shared temporal encoder: (batch * assets, lookback, d_model).
        temporal = embedded.permute(0, 2, 1, 3).reshape(
            batch * assets, lookback, self.d_model
        )
        temporal_attention = None
        for block in self.temporal_blocks:
            temporal, temporal_attention = block(
                temporal, return_attention=return_attention
            )

        asset_states = temporal[:, -1].reshape(batch, assets, self.d_model)
        asset_states, asset_attention = self.asset_block(
            asset_states, return_attention=return_attention
        )
        logits = self.score(asset_states).squeeze(-1)
        raw_weights = torch.softmax(logits / self.temperature, dim=-1)
        if self.constraint_method == "projection":
            weights = project_capped_simplex(raw_weights, self.max_weight)
        elif self.constraint_method == "straight_through":
            weights = project_capped_simplex_straight_through(
                raw_weights, self.max_weight
            )
        elif self.constraint_method in {"none", "soft_penalty"}:
            weights = raw_weights
        else:
            raise ValueError(f"Unknown constraint method: {self.constraint_method}")

        if return_attention or return_info:
            info = {
                "logits": logits,
                "raw_weights": raw_weights,
            }
            if return_attention:
                info.update(
                    {
                        "temporal": temporal_attention,
                        "asset": asset_attention,
                    }
                )
            return weights, info
        return weights
