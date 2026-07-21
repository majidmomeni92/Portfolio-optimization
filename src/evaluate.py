import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize

from baseline_models import create_recurrent_model
from model import PortfolioTransformer
from portfolio_utils import (
    compute_portfolio_returns,
    compute_turnover,
    project_capped_simplex,
    validate_max_weight,
)
from project_paths import (
    OUTPUT_METRICS_DIR,
    PROCESSED_DATA_DIR,
    checkpoint_path,
)


PERIODS_PER_YEAR = 52
DAYS_PER_YEAR = 365.25
CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_SAMPLES = 5000
BOOTSTRAP_BLOCK_LENGTH = 4


def validate_period_days(period_days, n_observations):
    """Return a validated calendar-day duration for every return observation."""
    values = np.asarray(period_days, dtype=np.float64)
    if values.shape != (n_observations,):
        raise ValueError(
            "period_days must be one-dimensional and match the return series."
        )
    if not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError("period_days must contain only finite positive values.")
    return values


def infer_period_days(dates):
    """Infer legacy period durations from period-end dates.

    New preprocessing runs save exact period durations.  This inference exists
    only so older artifacts remain readable; the first duration uses the
    median subsequent spacing because its true start date was not persisted.
    """
    parsed = np.asarray(dates).astype("datetime64[D]")
    if parsed.ndim != 1 or len(parsed) == 0:
        raise ValueError("dates must be a non-empty one-dimensional array.")
    if np.isnat(parsed).any():
        raise ValueError("dates contains an invalid date.")

    if len(parsed) == 1:
        return np.array([DAYS_PER_YEAR / PERIODS_PER_YEAR], dtype=np.float64)
    differences = np.diff(parsed).astype("timedelta64[D]").astype(np.float64)
    if np.any(differences <= 0.0):
        raise ValueError("dates must be strictly increasing.")
    first_duration = float(np.median(differences))
    return np.concatenate(([first_duration], differences))


def load_period_days(dates, path):
    """Load exact saved durations, with an explicitly labelled legacy fallback."""
    path = Path(path)
    if path.exists():
        return (
            validate_period_days(np.load(path), len(dates)),
            "saved_period_days",
        )
    return infer_period_days(dates), "legacy/inferred"


def annualization_parameters(period_days, n_observations=None):
    """Return elapsed calendar time and the matching observations-per-year."""
    if n_observations is None:
        n_observations = len(period_days)
    values = validate_period_days(period_days, n_observations)
    elapsed_days = float(values.sum())
    elapsed_years = elapsed_days / DAYS_PER_YEAR
    periods_per_year = n_observations / elapsed_years
    return elapsed_days, elapsed_years, periods_per_year


def sharpe_from_excess_returns(excess_returns, periods_per_year, axis=None):
    """Annualized Sharpe whose numerator and denominator both use excess returns."""
    values = np.asarray(excess_returns, dtype=np.float64)
    if not np.isfinite(periods_per_year) or periods_per_year <= 0.0:
        raise ValueError("periods_per_year must be finite and positive.")
    mean = values.mean(axis=axis)
    std = values.std(axis=axis, ddof=1)
    return mean / np.maximum(std, 1e-12) * np.sqrt(periods_per_year)


def trailing_one_year_cumulative_return(period_returns, period_days):
    """Compound exactly one trailing calendar year, prorating a boundary period."""
    period_returns = np.asarray(period_returns, dtype=np.float64)
    period_days = validate_period_days(period_days, len(period_returns))
    if period_days.sum() < DAYS_PER_YEAR:
        return np.nan

    remaining_days = DAYS_PER_YEAR
    growth = 1.0
    for period_return, days in zip(period_returns[::-1], period_days[::-1]):
        if period_return < -1.0:
            raise ValueError("Simple period returns cannot be below -100%.")
        included_days = min(float(days), remaining_days)
        growth *= (1.0 + period_return) ** (included_days / days)
        remaining_days -= included_days
        if remaining_days <= 1e-12:
            break
    return growth - 1.0


def load_checkpoint(path, device):
    # Checkpoints are produced locally by this repository and include training
    # metadata in addition to tensors, so PyTorch's weights-only loader is not
    # appropriate here.
    checkpoint = torch.load(
        checkpoint_path(path), map_location=device, weights_only=False
    )
    model = PortfolioTransformer(
        n_features=checkpoint["n_features"],
        n_assets=checkpoint["n_assets"],
        **checkpoint["model_config"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def strategy_returns(weights, asset_returns, transaction_cost, turnover_override=None):
    weights_t = torch.as_tensor(weights, dtype=torch.float64)
    returns_t = torch.as_tensor(asset_returns, dtype=torch.float64)
    gross = compute_portfolio_returns(weights_t, returns_t).numpy()
    turnover = (
        compute_turnover(weights_t, returns_t).numpy()
        if turnover_override is None
        else np.asarray(turnover_override, dtype=np.float64)
    )
    net = gross - transaction_cost * turnover
    return net, turnover


def metrics(period_returns, risk_free, turnover, period_days=None):
    period_returns = np.asarray(period_returns, dtype=np.float64)
    risk_free = np.asarray(risk_free, dtype=np.float64)
    turnover = np.asarray(turnover, dtype=np.float64)
    if period_returns.ndim != 1 or len(period_returns) == 0:
        raise ValueError("period_returns must be a non-empty one-dimensional array.")
    if (
        risk_free.shape != period_returns.shape
        or turnover.shape != period_returns.shape
    ):
        raise ValueError("risk_free and turnover must match period_returns.")
    if period_days is None:
        # Backward-compatible nominal weekly timing for direct legacy callers.
        period_days = np.full(
            len(period_returns), DAYS_PER_YEAR / PERIODS_PER_YEAR, dtype=np.float64
        )
    period_days = validate_period_days(period_days, len(period_returns))
    _, elapsed_years, periods_per_year = annualization_parameters(
        period_days, len(period_returns)
    )

    excess = period_returns - risk_free
    return_std = period_returns.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    if np.any(period_returns < -1.0):
        raise ValueError("Simple period returns cannot be below -100%.")
    wealth = np.concatenate(([1.0], np.cumprod(1.0 + period_returns)))
    drawdown = wealth / np.maximum.accumulate(wealth) - 1.0
    tail_count = max(1, int(np.ceil((1.0 - CONFIDENCE_LEVEL) * len(period_returns))))
    cvar = max(0.0, -np.sort(period_returns)[:tail_count].mean())
    annual_return = wealth[-1] ** (1.0 / elapsed_years) - 1.0
    one_year_cumulative_return = trailing_one_year_cumulative_return(
        period_returns, period_days
    )

    # With no negative excess-return observations, Sortino is undefined rather
    # than infinite; NaN avoids presenting an unstable denominator as evidence.
    sortino = (
        np.nan
        if downside < 1e-12
        else excess.mean() / downside * np.sqrt(periods_per_year)
    )

    return {
        "cumulative_return": wealth[-1] - 1.0,
        "one_year_cumulative_return": one_year_cumulative_return,
        "annual_return": annual_return,
        "annual_volatility": return_std * np.sqrt(periods_per_year),
        "sharpe": sharpe_from_excess_returns(excess, periods_per_year),
        "sortino": sortino,
        "max_drawdown": drawdown.min(),
        "cvar_95": cvar,
        "turnover": turnover.mean(),
    }


def print_metrics(name, values):
    print(
        f"{name:14s} | CumRet={values['cumulative_return']:.3f} | "
        f"1YrCumRet={values['one_year_cumulative_return']:.3f} | "
        f"AnnRet={values['annual_return']:.3f} | "
        f"Vol={values['annual_volatility']:.3f} | "
        f"Sharpe={values['sharpe']:.3f} | "
        f"Sortino={values['sortino']:.3f} | "
        f"MDD={values['max_drawdown']:.3f} | "
        f"CVaR95={values['cvar_95']:.3f} | "
        f"Turnover={values['turnover']:.3f}"
    )


def cap_weights(weights, max_weight):
    return project_capped_simplex(
        torch.as_tensor(weights, dtype=torch.float64), max_weight
    ).numpy()


def equal_weights(n_periods, n_assets, max_weight=1.0):
    return cap_weights(np.full((n_periods, n_assets), 1.0 / n_assets), max_weight)


def inverse_volatility_weights(train_returns, n_periods, max_weight=1.0):
    inverse_vol = 1.0 / np.maximum(train_returns.std(axis=0), 1e-6)
    weights = inverse_vol / inverse_vol.sum()
    return cap_weights(np.repeat(weights[None, :], n_periods, axis=0), max_weight)


def markowitz_weights(train_returns, train_rf, n_periods, max_weight=1.0):
    mean = train_returns.mean(axis=0) - train_rf.mean()
    covariance = np.cov(train_returns, rowvar=False)
    covariance += np.eye(covariance.shape[0]) * 1e-6
    n_assets = train_returns.shape[1]

    def objective(weights):
        portfolio_mean = weights @ mean
        portfolio_vol = np.sqrt(weights @ covariance @ weights)
        return -portfolio_mean / (portfolio_vol + 1e-12)

    result = minimize(
        objective,
        np.full(n_assets, 1.0 / n_assets),
        method="SLSQP",
        bounds=[(0.0, max_weight)] * n_assets,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(f"Markowitz optimization failed: {result.message}")
    return np.repeat(result.x[None, :], n_periods, axis=0)


def buy_and_hold_weights(asset_returns, max_weight=1.0):
    n_periods, n_assets = asset_returns.shape
    weights = np.empty((n_periods, n_assets), dtype=np.float64)
    current = np.full(n_assets, 1.0 / n_assets)
    for t in range(n_periods):
        weights[t] = cap_weights(current[None, :], max_weight)[0]
        values = weights[t] * (1.0 + asset_returns[t])
        current = values / values.sum()
    return weights


def buy_and_hold_turnover(weights, asset_returns):
    """Turnover required only when a capped buy-and-hold portfolio is reset."""
    turnover = np.zeros(len(weights), dtype=np.float64)
    for t in range(1, len(weights)):
        drifted = weights[t - 1] * (1.0 + asset_returns[t - 1])
        drifted /= drifted.sum()
        turnover[t] = 0.5 * np.abs(weights[t] - drifted).sum()
    return turnover


def circular_block_bootstrap_indices(
    n_observations,
    n_samples=BOOTSTRAP_SAMPLES,
    block_length=BOOTSTRAP_BLOCK_LENGTH,
    seed=42,
):
    """Circular moving-block bootstrap indices for short return series."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_observations / block_length))
    starts = rng.integers(0, n_observations, size=(n_samples, n_blocks))
    offsets = np.arange(block_length)
    indices = (starts[..., None] + offsets) % n_observations
    return indices.reshape(n_samples, -1)[:, :n_observations]


def bootstrap_sharpe(excess_returns, indices, periods_per_year=PERIODS_PER_YEAR):
    samples = excess_returns[indices]
    return sharpe_from_excess_returns(samples, periods_per_year, axis=1)


def model_weights(model, x_test, device):
    result = []
    with torch.inference_mode():
        for start in range(0, len(x_test), 32):
            batch = torch.from_numpy(x_test[start : start + 32]).float().to(device)
            result.append(model(batch).cpu().numpy())
    return np.concatenate(result)


def recurrent_weights(path, x_test, device):
    checkpoint = torch.load(
        checkpoint_path(path), map_location=device, weights_only=False
    )
    model = create_recurrent_model(
        checkpoint["kind"],
        checkpoint["n_features"],
        checkpoint["n_assets"],
        max_weight=checkpoint.get("max_weight", 1.0),
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(x_test), 32):
            batch = torch.from_numpy(x_test[start : start + 32]).float().to(device)
            result.append(model(batch).cpu().numpy())
    return np.concatenate(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", default="best_model.pt")
    parser.add_argument("--lstm-checkpoint-path", default="best_lstm.pt")
    parser.add_argument("--bilstm-checkpoint-path", default="best_bilstm.pt")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument(
        "--bootstrap-block-length", type=int, default=BOOTSTRAP_BLOCK_LENGTH
    )
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument(
        "--max-weight",
        type=float,
        default=None,
        help="Override the checkpoint cap for every strategy; default uses checkpoint metadata.",
    )
    args = parser.parse_args()
    if args.bootstrap_samples < 100:
        raise ValueError("bootstrap-samples must be at least 100.")
    if args.bootstrap_block_length < 1:
        raise ValueError("bootstrap-block-length must be positive.")

    x_test = np.nan_to_num(np.load(PROCESSED_DATA_DIR / "X_test.npy"))
    r_test = np.nan_to_num(np.load(PROCESSED_DATA_DIR / "R_test.npy"))
    rf_test = np.nan_to_num(np.load(PROCESSED_DATA_DIR / "RF_test.npy"))
    r_train = np.nan_to_num(np.load(PROCESSED_DATA_DIR / "R_train.npy"))
    rf_train = np.nan_to_num(np.load(PROCESSED_DATA_DIR / "RF_train.npy"))
    dates_test = np.load(PROCESSED_DATA_DIR / "dates_test.npy")
    period_days, period_days_source = load_period_days(
        dates_test, PROCESSED_DATA_DIR / "period_days_test.npy"
    )
    elapsed_days, elapsed_years, periods_per_year = annualization_parameters(
        period_days, len(r_test)
    )
    stocks = np.load(PROCESSED_DATA_DIR / "stocks.npy")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint_path, device)
    transaction_cost = checkpoint["transaction_cost"]
    max_weight = (
        checkpoint.get("model_config", {}).get("max_weight", 1.0)
        if args.max_weight is None
        else args.max_weight
    )
    validate_max_weight(max_weight, r_test.shape[1])

    strategies = {
        "Transformer": cap_weights(model_weights(model, x_test, device), max_weight),
        "Equal weight": equal_weights(len(r_test), r_test.shape[1], max_weight),
        "Inverse vol": inverse_volatility_weights(r_train, len(r_test), max_weight),
        "Markowitz": markowitz_weights(r_train, rf_train, len(r_test), max_weight),
        "Buy and hold": buy_and_hold_weights(r_test, max_weight),
    }
    for name, path in [
        ("LSTM", args.lstm_checkpoint_path),
        ("BiLSTM", args.bilstm_checkpoint_path),
    ]:
        try:
            strategies[name] = cap_weights(
                recurrent_weights(path, x_test, device), max_weight
            )
        except FileNotFoundError:
            pass

    rows = []
    strategy_period_returns = {}
    strategy_turnovers = {}
    for name, weights in strategies.items():
        returns, turnover = strategy_returns(
            weights,
            r_test,
            transaction_cost,
        )
        values = metrics(returns, rf_test, turnover, period_days=period_days)
        print_metrics(name, values)
        rows.append(
            {
                "strategy": name,
                "maximum_weight_observed": float(weights.max()),
                **values,
            }
        )
        strategy_period_returns[name] = returns
        strategy_turnovers[name] = turnover

    bootstrap_indices = circular_block_bootstrap_indices(
        len(r_test),
        n_samples=args.bootstrap_samples,
        block_length=args.bootstrap_block_length,
        seed=args.bootstrap_seed,
    )
    bootstrap_values = {}
    for row in rows:
        name = row["strategy"]
        boot = bootstrap_sharpe(
            strategy_period_returns[name] - rf_test,
            bootstrap_indices,
            periods_per_year=periods_per_year,
        )
        bootstrap_values[name] = boot
        row["sharpe_ci_95_lower"] = np.quantile(boot, 0.025)
        row["sharpe_ci_95_upper"] = np.quantile(boot, 0.975)

    transformer_weights = strategies["Transformer"]
    fixed_income = {"اعتماد", "افران", "امين يكم"}
    fixed_income_indices = [
        index for index, stock in enumerate(stocks) if stock in fixed_income
    ]
    fixed_income_weight = transformer_weights[:, fixed_income_indices].sum(axis=1)
    print(
        f"Weight diagnostics | max={transformer_weights.max(axis=1).mean():.3f} | "
        f"effective assets="
        f"{(1.0 / np.square(transformer_weights).sum(axis=1)).mean():.2f} | "
        f"fixed-income funds={fixed_income_weight.mean():.3f}"
    )

    output_dir = (
        OUTPUT_METRICS_DIR
        if args.output_dir is None
        else Path(args.output_dir).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        output_dir / "evaluation_metrics.csv", index=False, encoding="utf-8-sig"
    )
    transformer_bootstrap = bootstrap_values["Transformer"]
    comparison_rows = []
    for name, boot in bootstrap_values.items():
        if name == "Transformer":
            continue
        difference = transformer_bootstrap - boot
        observed_difference = next(
            row["sharpe"] for row in rows if row["strategy"] == "Transformer"
        ) - next(row["sharpe"] for row in rows if row["strategy"] == name)
        # A resampled distribution is centered on the observed effect, not the
        # null.  Center it before calculating a one-sided H0: difference <= 0
        # bootstrap p-value.  The uncentered tail probability is descriptive,
        # but is not a calibrated null-hypothesis p-value.
        null_difference = difference - observed_difference
        comparison_rows.append(
            {
                "comparison": f"Transformer - {name}",
                "sharpe_difference": observed_difference,
                "ci_95_lower": np.quantile(difference, 0.025),
                "ci_95_upper": np.quantile(difference, 0.975),
                "one_sided_bootstrap_p": (
                    np.count_nonzero(null_difference >= observed_difference) + 1
                )
                / (len(null_difference) + 1),
            }
        )
    comparison_frame = pd.DataFrame(comparison_rows)
    ordered = comparison_frame["one_sided_bootstrap_p"].sort_values().index
    adjusted = pd.Series(index=comparison_frame.index, dtype=float)
    running_max = 0.0
    for rank, index in enumerate(ordered, start=1):
        candidate = min(
            1.0,
            (len(comparison_frame) - rank + 1)
            * comparison_frame.at[index, "one_sided_bootstrap_p"],
        )
        running_max = max(running_max, candidate)
        adjusted.at[index] = running_max
    comparison_frame["one_sided_bootstrap_p_holm"] = adjusted
    comparison_frame.to_csv(
        output_dir / "sharpe_bootstrap_comparisons.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return_frame = pd.DataFrame(
        {name: values for name, values in strategy_period_returns.items()}
    )
    return_frame.insert(0, "date", dates_test.astype(str))
    return_frame.insert(1, "period_days", period_days)
    return_frame.to_csv(
        output_dir / "strategy_period_returns.csv",
        index=False,
        encoding="utf-8-sig",
    )
    weight_frame = pd.DataFrame(transformer_weights, columns=stocks)
    weight_frame.insert(0, "date", dates_test.astype(str))
    weight_frame.to_csv(
        output_dir / "transformer_weights.csv", index=False, encoding="utf-8-sig"
    )

    markowitz_frame = pd.DataFrame(
        {
            "stock": stocks,
            "weight": strategies["Markowitz"][0],
            "train_return_mean": r_train.mean(axis=0),
            "train_return_std": r_train.std(axis=0, ddof=1),
            "test_return_mean": r_test.mean(axis=0),
            "test_return_std": r_test.std(axis=0, ddof=1),
        }
    ).sort_values("weight", ascending=False)
    markowitz_frame.to_csv(
        output_dir / "markowitz_audit.csv", index=False, encoding="utf-8-sig"
    )
    (output_dir / "evaluation_protocol.json").write_text(
        json.dumps(
            {
                "period_days_source": period_days_source,
                "elapsed_days": elapsed_days,
                "elapsed_years": elapsed_years,
                "periods_per_year": periods_per_year,
                "test_observations": int(len(r_test)),
                "transaction_cost": float(transaction_cost),
                "max_weight": float(max_weight),
                "markowitz_estimation_sample": "R_train and RF_train only",
                "markowitz_constraints": {
                    "long_only": True,
                    "fully_invested": True,
                    "max_weight": float(max_weight),
                },
                "bootstrap": {
                    "method": "paired circular moving-block bootstrap; centered null p-values; Holm correction across comparisons",
                    "samples": args.bootstrap_samples,
                    "block_length": args.bootstrap_block_length,
                    "seed": args.bootstrap_seed,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
