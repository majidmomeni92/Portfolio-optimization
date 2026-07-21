import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import DAYS_PER_YEAR, load_checkpoint, load_period_days, model_weights
from project_paths import OUTPUT_EXPLANATIONS_DIR, PROCESSED_DATA_DIR


DEFAULT_DAYS_PER_YEAR = DAYS_PER_YEAR
DEFAULT_PERIOD_DAYS = DAYS_PER_YEAR / 52.0


def model_outputs(model, samples, device, batch_size=64):
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            batch = torch.from_numpy(samples[start : start + batch_size]).float()
            outputs.append(model(batch.to(device)).cpu().numpy())
    return np.concatenate(outputs)


def permutation_shapley(
    model, x, groups, device, baseline=None, permutations=32, seed=42
):
    """Monte Carlo Shapley values for groups of input cells."""
    rng = np.random.default_rng(seed)
    contributions = np.zeros((len(groups), model.n_assets), dtype=np.float64)
    if baseline is None:
        baseline = np.zeros_like(x)
    else:
        baseline = np.broadcast_to(baseline, x.shape).copy()

    for _ in range(permutations):
        order = rng.permutation(len(groups))
        states = [baseline.copy()]
        current = baseline.copy()
        for group_index in order:
            current = current.copy()
            groups[group_index](current, x)
            states.append(current)
        values = model_outputs(model, np.stack(states), device)
        marginal = values[1:] - values[:-1]
        for position, group_index in enumerate(order):
            contributions[group_index] += marginal[position]

    return contributions / permutations


def feature_groups(n_features):
    groups = []
    for feature in range(n_features):

        def add_feature(current, original, feature=feature):
            current[:, :, feature] = original[:, :, feature]

        groups.append(add_feature)
    return groups


def temporal_groups(lookback, window=10):
    groups = []
    labels = []
    for start in range(0, lookback, window):
        end = min(start + window, lookback)

        def add_window(current, original, start=start, end=end):
            current[start:end] = original[start:end]

        groups.append(add_window)
        labels.append(f"days_{start + 1}_{end}")
    return groups, labels


def _period_series(values, n_periods, name):
    """Return a finite one-dimensional series broadcast to ``n_periods``."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim == 2 and values.shape[1] == 1:
        values = values[:, 0]
    try:
        values = np.broadcast_to(values, (n_periods,)).copy()
    except ValueError as exc:
        raise ValueError(
            f"{name} must be scalar or have one value per period."
        ) from exc
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values.")
    return values


def _period_days_series(period_days, n_periods):
    period_days = _period_series(period_days, n_periods, "period_days")
    if np.any(period_days <= 0.0):
        raise ValueError("period_days must contain only positive durations.")
    return period_days


def _validate_portfolio_inputs(weights, returns, days_per_year):
    weights = np.asarray(weights, dtype=np.float64)
    returns = np.asarray(returns, dtype=np.float64)
    if weights.ndim != 2 or returns.ndim != 2 or weights.shape != returns.shape:
        raise ValueError("weights and returns must be equally shaped 2-D arrays.")
    if weights.shape[0] < 2:
        raise ValueError("At least two holding periods are required for Sharpe value.")
    if not np.isfinite(weights).all() or not np.isfinite(returns).all():
        raise ValueError("weights and returns must contain only finite values.")
    if np.any(weights < -1e-10):
        raise ValueError("Portfolio Shapley requires long-only risky weights.")
    if np.any(returns < -1.0):
        raise ValueError("Simple returns cannot be below -100%.")
    if np.any(weights.sum(axis=1) > 1.0 + 1e-6):
        raise ValueError("Risky weights cannot sum to more than one.")
    if not np.isfinite(days_per_year) or days_per_year <= 0:
        raise ValueError("days_per_year must be finite and positive.")
    return weights, returns


def portfolio_coalition_value(
    weights,
    returns,
    risk_free,
    mask,
    transaction_cost=0.0,
    period_days=DEFAULT_PERIOD_DAYS,
    days_per_year=DEFAULT_DAYS_PER_YEAR,
    return_details=False,
):
    """Annualized net Sharpe value for a risky-asset coalition.

    Selected risky target weights are kept exactly as produced by the model.
    Their omitted mass is held as an explicit cash asset earning the supplied
    holding-period risk-free return.  One-way turnover compares each target
    risky-plus-cash portfolio with the previous target after return drift;
    initial portfolio formation is excluded, consistently with evaluation.
    """
    weights, returns = _validate_portfolio_inputs(weights, returns, days_per_year)
    risk_free = _period_series(risk_free, len(weights), "risk_free")
    period_days = _period_days_series(period_days, len(weights))
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (weights.shape[1],):
        raise ValueError("mask must contain one Boolean value per risky asset.")
    if transaction_cost < 0:
        raise ValueError("transaction_cost cannot be negative.")

    risky_weights = weights * mask[None, :]
    cash_weights = 1.0 - risky_weights.sum(axis=1)
    # Model weights can exceed one by a few ulps after float32 projection.  Do
    # not renormalize selected risky weights; absorb only that numerical dust.
    cash_weights[np.abs(cash_weights) < 1e-10] = 0.0
    if np.any(cash_weights < -1e-6):
        raise ValueError("Coalition risky weights leave a negative cash balance.")
    cash_weights = np.maximum(cash_weights, 0.0)

    gross_returns = (risky_weights * returns).sum(axis=1) + cash_weights * risk_free
    target_weights = np.column_stack([risky_weights, cash_weights])
    component_returns = np.column_stack([returns, risk_free])
    turnover = np.zeros(len(weights), dtype=np.float64)
    previous_values = target_weights[:-1] * (1.0 + component_returns[:-1])
    previous_totals = previous_values.sum(axis=1, keepdims=True)
    if np.any(previous_totals <= 0.0):
        raise ValueError("Coalition value must remain positive for turnover.")
    drifted_previous = previous_values / previous_totals
    turnover[1:] = 0.5 * np.abs(target_weights[1:] - drifted_previous).sum(axis=1)

    net_returns = gross_returns - float(transaction_cost) * turnover
    excess_returns = net_returns - risk_free
    volatility = excess_returns.std(ddof=1)
    elapsed_days = float(period_days.sum())
    periods_per_year = len(period_days) / (elapsed_days / float(days_per_year))
    value = excess_returns.mean() / (volatility + 1e-12) * np.sqrt(periods_per_year)
    if not return_details:
        return float(value)
    return float(value), {
        "risky_weights": risky_weights,
        "cash_weights": cash_weights,
        "gross_returns": gross_returns,
        "turnover": turnover,
        "net_returns": net_returns,
        "excess_returns": excess_returns,
        "period_days": period_days,
        "elapsed_days": elapsed_days,
        "periods_per_year": periods_per_year,
    }


def portfolio_shapley(
    weights,
    returns,
    risk_free,
    permutations=256,
    seed=42,
    transaction_cost=0.0,
    period_days=DEFAULT_PERIOD_DAYS,
    days_per_year=DEFAULT_DAYS_PER_YEAR,
    return_metadata=False,
):
    """Permutation Shapley values for an explicit risky-assets-plus-cash game.

    The original first five positional arguments remain compatible with the
    earlier API.  New financial assumptions are keyword arguments so callers
    can reproduce the value function explicitly.
    """
    weights, returns = _validate_portfolio_inputs(weights, returns, days_per_year)
    risk_free = _period_series(risk_free, len(weights), "risk_free")
    period_days = _period_days_series(period_days, len(weights))
    if permutations < 1:
        raise ValueError("permutations must be positive.")
    rng = np.random.default_rng(seed)
    n_assets = returns.shape[1]
    result = np.zeros(n_assets, dtype=np.float64)

    def coalition_value(mask):
        return portfolio_coalition_value(
            weights,
            returns,
            risk_free,
            mask,
            transaction_cost=transaction_cost,
            period_days=period_days,
            days_per_year=days_per_year,
        )

    for _ in range(permutations):
        order = rng.permutation(n_assets)
        mask = np.zeros(n_assets, dtype=bool)
        previous_value = coalition_value(mask)
        for asset in order:
            mask[asset] = True
            value = coalition_value(mask)
            result[asset] += value - previous_value
            previous_value = value
    result /= permutations
    if not return_metadata:
        return result
    metadata = {
        "method_version": 2,
        "value_function": "annualized Sharpe ratio of net excess period returns",
        "coalition_policy": (
            "selected risky target weights are unchanged; omitted risky "
            "weight is allocated to explicit cash"
        ),
        "baseline": (
            "empty coalition is 100% cash earning the period risk-free return; "
            "therefore v(empty)=0 under this value function"
        ),
        "cash_return": "period-specific risk_free input",
        "turnover_definition": (
            "drift-adjusted one-way turnover over risky assets plus cash; "
            "initial formation excluded"
        ),
        "transaction_cost": float(transaction_cost),
        "period_days": period_days.tolist(),
        "elapsed_days": float(period_days.sum()),
        "days_per_year": float(days_per_year),
        "periods_per_year": len(period_days)
        / (float(period_days.sum()) / float(days_per_year)),
        "permutations": int(permutations),
        "permutation_seed": int(seed),
    }
    return result, metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", default="best_model.pt")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument(
        "--transaction-cost",
        type=float,
        default=None,
        help="Override checkpoint transaction cost for portfolio Shapley.",
    )
    parser.add_argument(
        "--period-days",
        type=float,
        default=None,
        help=(
            "Override every saved holding-period calendar duration. By default "
            "period_days_test.npy is used."
        ),
    )
    parser.add_argument("--days-per-year", type=float, default=DEFAULT_DAYS_PER_YEAR)
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    output_dir = (
        OUTPUT_EXPLANATIONS_DIR
        if args.output_dir is None
        else Path(args.output_dir).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    x_test = np.load(PROCESSED_DATA_DIR / "X_test.npy")
    x_train = np.load(PROCESSED_DATA_DIR / "X_train.npy")
    r_test = np.load(PROCESSED_DATA_DIR / "R_test.npy")
    rf_test = np.nan_to_num(np.load(PROCESSED_DATA_DIR / "RF_test.npy"))
    dates_test = np.load(PROCESSED_DATA_DIR / "dates_test.npy")
    features = np.load(PROCESSED_DATA_DIR / "features.npy")
    stocks = np.load(PROCESSED_DATA_DIR / "stocks.npy")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint_path, device)
    if args.period_days is None:
        period_days, period_days_source = load_period_days(
            dates_test, PROCESSED_DATA_DIR / "period_days_test.npy"
        )
    else:
        period_days = np.full(len(r_test), args.period_days, dtype=np.float64)
        period_days_source = "command_line_constant_override"
    transaction_cost = (
        checkpoint.get("transaction_cost", 0.0)
        if args.transaction_cost is None
        else args.transaction_cost
    )
    sample = x_test[-1]
    # Training-distribution mean is a defensible missing-feature reference.
    # A zero baseline would mean "training mean" only for z-scored columns,
    # but would incorrectly mean "training minimum" for Min-Max columns.
    baseline = x_train.mean(axis=(0, 1, 2), keepdims=False)

    feature_values = permutation_shapley(
        model,
        sample,
        feature_groups(sample.shape[-1]),
        device,
        baseline=baseline,
        permutations=32,
    )
    feature_summary = pd.DataFrame(
        {
            "feature": features,
            "mean_abs_shapley": np.abs(feature_values).mean(axis=1),
            "max_abs_shapley": np.abs(feature_values).max(axis=1),
            "asset_attribution_dispersion": feature_values.std(axis=1, ddof=0),
        }
    ).sort_values("mean_abs_shapley", ascending=False)
    feature_summary.to_csv(
        output_dir / "feature_shapley.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(feature_values, index=features, columns=stocks).to_csv(
        output_dir / "feature_asset_shapley.csv", encoding="utf-8-sig"
    )

    time_groups, time_labels = temporal_groups(sample.shape[0], window=10)
    temporal_values = permutation_shapley(
        model, sample, time_groups, device, baseline=baseline, permutations=64
    )
    temporal_frame = pd.DataFrame(
        {
            "window": time_labels,
            "mean_abs_shapley": np.abs(temporal_values).mean(axis=1),
            "max_abs_shapley": np.abs(temporal_values).max(axis=1),
            "asset_attribution_dispersion": temporal_values.std(axis=1, ddof=0),
        }
    ).sort_values("mean_abs_shapley", ascending=False)
    temporal_frame.to_csv(
        output_dir / "temporal_window_shapley.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(temporal_values, index=time_labels, columns=stocks).to_csv(
        output_dir / "temporal_asset_shapley.csv", encoding="utf-8-sig"
    )

    weights = model_weights(model, x_test, device)
    portfolio_values, portfolio_metadata = portfolio_shapley(
        weights,
        r_test,
        rf_test,
        transaction_cost=transaction_cost,
        period_days=period_days,
        days_per_year=args.days_per_year,
        return_metadata=True,
    )
    portfolio_metadata["period_days_source"] = period_days_source
    pd.DataFrame({"stock": stocks, "portfolio_shapley": portfolio_values}).sort_values(
        "portfolio_shapley", ascending=False
    ).to_csv(
        output_dir / "portfolio_shapley.csv",
        index=False,
        encoding="utf-8-sig",
    )
    explanation_metadata = {
        "schema_version": 2,
        "scope": "local input attribution for the final test observation",
        "input_shapley": {
            "baseline": (
                "per-feature training-distribution mean, computed across train "
                "samples, lookback times, and assets, then broadcast to the "
                "explained sample"
            ),
            "feature_players": int(len(features)),
            "feature_permutations": 32,
            "temporal_players": time_labels,
            "temporal_permutations": 64,
            "reported_direction": (
                "signed attributions are retained only in feature-by-asset and "
                "time-window-by-asset matrices; across-output signed means are "
                "not reported because portfolio weights sum to one"
            ),
        },
        "portfolio_shapley": portfolio_metadata,
    }
    (output_dir / "explanation_metadata.json").write_text(
        json.dumps(explanation_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"Explanations saved in {output_dir.resolve()}")


if __name__ == "__main__":
    main()
