import torch
import torch.nn as nn

from portfolio_utils import project_capped_simplex


class RecurrentPortfolioModel(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_assets: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        bidirectional: bool = False,
        dropout: float = 0.1,
        max_weight: float = 1.0,
    ):
        super().__init__()
        self.n_assets = n_assets
        self.max_weight = max_weight
        self.input_projection = nn.Linear(n_features, hidden_size)
        self.recurrent = nn.LSTM(
            input_size=hidden_size * n_assets,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        output_size = hidden_size * (2 if bidirectional else 1)
        self.output = nn.Linear(output_size, n_assets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, lookback, assets, _ = x.shape
        embedded = self.input_projection(torch.nan_to_num(x))
        sequence = embedded.reshape(batch, lookback, assets * embedded.size(-1))
        _, (hidden, _) = self.recurrent(sequence)
        if self.recurrent.bidirectional:
            # The last output timestep does not contain the full backward
            # history.  Concatenate the final forward/backward states instead.
            representation = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        else:
            representation = hidden[-1]
        logits = self.output(representation)
        return project_capped_simplex(torch.softmax(logits, dim=-1), self.max_weight)


def create_recurrent_model(kind, n_features, n_assets, max_weight=1.0):
    if kind == "lstm":
        return RecurrentPortfolioModel(
            n_features, n_assets, bidirectional=False, max_weight=max_weight
        )
    if kind == "bilstm":
        return RecurrentPortfolioModel(
            n_features, n_assets, bidirectional=True, max_weight=max_weight
        )
    raise ValueError(f"Unknown recurrent model kind: {kind}")
