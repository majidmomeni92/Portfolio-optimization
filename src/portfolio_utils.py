import torch


def validate_max_weight(max_weight: float, n_assets: int) -> None:
    """Validate feasibility of a long-only, fully-invested weight cap."""
    if not 0.0 < max_weight <= 1.0:
        raise ValueError("max_weight must be in the interval (0, 1].")
    if max_weight * n_assets < 1.0 - 1e-8:
        raise ValueError("Infeasible cap: max_weight must be at least 1 / n_assets.")


def project_capped_simplex(weights: torch.Tensor, max_weight: float) -> torch.Tensor:
    """Project vectors onto {w: sum(w)=1, 0<=w_i<=max_weight}.

    Bisection is differentiable almost everywhere and keeps the portfolio
    fully invested without allowing leverage or short-selling.
    """
    validate_max_weight(max_weight, weights.size(-1))
    if max_weight >= 1.0:
        return weights

    lower = (weights - max_weight).amin(dim=-1, keepdim=True)
    upper = weights.amax(dim=-1, keepdim=True)
    for _ in range(48):
        threshold = (lower + upper) / 2.0
        projected = torch.clamp(weights - threshold, min=0.0, max=max_weight)
        too_large = projected.sum(dim=-1, keepdim=True) > 1.0
        lower = torch.where(too_large, threshold, lower)
        upper = torch.where(too_large, upper, threshold)
    return torch.clamp(weights - upper, min=0.0, max=max_weight)


def project_capped_simplex_straight_through(
    weights: torch.Tensor, max_weight: float
) -> torch.Tensor:
    """Exact capped-simplex forward pass with an identity backward surrogate.

    The bisection map is piecewise differentiable and its active-set derivative
    is discontinuous.  This estimator retains the exact feasible portfolio in
    the forward pass while passing the pre-projection gradient backwards.
    """
    projected = project_capped_simplex(weights, max_weight)
    return weights + (projected - weights).detach()


def compute_portfolio_returns(weights, asset_returns):
    """Compute one holding-period portfolio return per sample."""
    return (weights * asset_returns).sum(dim=-1)


def _drift_weights(weights: torch.Tensor, asset_returns: torch.Tensor) -> torch.Tensor:
    """Convert target weights into pre-trade weights after one holding period."""
    if weights.shape != asset_returns.shape:
        raise ValueError("weights and asset_returns must have the same shape.")
    if torch.any(asset_returns < -1.0):
        raise ValueError("Simple asset returns cannot be below -100%.")

    values = weights * (1.0 + asset_returns)
    totals = values.sum(dim=-1, keepdim=True)
    if torch.any(totals <= 0.0):
        raise ValueError(
            "Portfolio value must stay positive when turnover is computed."
        )
    return values / totals


def compute_turnover(
    weights: torch.Tensor,
    asset_returns: torch.Tensor,
    previous_weights: torch.Tensor | None = None,
    previous_asset_returns: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drift-adjusted one-way turnover for a self-financing portfolio.

    Initial formation cost is excluded.  At every later rebalance, the target
    portfolio is compared with the previous target after it has drifted with
    the asset returns realized during the intervening holding period.
    """
    if weights.shape != asset_returns.shape:
        raise ValueError("weights and asset_returns must have the same shape.")
    if weights.size(0) == 0:
        return weights.new_empty(0)

    if (previous_weights is None) != (previous_asset_returns is None):
        raise ValueError(
            "previous_weights and previous_asset_returns must be provided together."
        )

    if previous_weights is None:
        first = weights.new_zeros(1)
    else:
        drifted_previous = _drift_weights(
            previous_weights.view(1, -1), previous_asset_returns.view(1, -1)
        )[0]
        first = 0.5 * torch.abs(weights[0] - drifted_previous).sum().view(1)

    if weights.size(0) == 1:
        return first
    drifted = _drift_weights(weights[:-1], asset_returns[:-1])
    remaining = 0.5 * torch.abs(weights[1:] - drifted).sum(dim=-1)
    return torch.cat([first, remaining])


def sharpe_ratio_loss(
    asset_returns: torch.Tensor,
    weights: torch.Tensor,
    risk_free: torch.Tensor,
    previous_weights: torch.Tensor | None = None,
    previous_asset_returns: torch.Tensor | None = None,
    entropy_coefficient: float = 0.01,
    transaction_cost: float = 0.001,
    eps: float = 1e-6,
):
    gross_returns = compute_portfolio_returns(weights, asset_returns)
    turnover = compute_turnover(
        weights,
        asset_returns,
        previous_weights=previous_weights,
        previous_asset_returns=previous_asset_returns,
    )
    net_returns = gross_returns - transaction_cost * turnover
    excess_returns = net_returns - risk_free

    mean_excess = excess_returns.mean()
    # The numerator and denominator must describe the same excess-return
    # process.  A time-varying risk-free series can have non-zero volatility.
    volatility = excess_returns.std(unbiased=False).clamp_min(eps)
    sharpe = mean_excess / volatility

    entropy = (
        -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log()).sum(dim=-1).mean()
    )
    loss = -sharpe - entropy_coefficient * entropy

    diagnostics = {
        "sharpe": sharpe.detach(),
        "entropy": entropy.detach(),
        "turnover": turnover.mean().detach(),
        "net_return": net_returns.mean().detach(),
    }
    return loss, diagnostics
