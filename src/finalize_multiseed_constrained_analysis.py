"""Create post-selection multiseed summaries and paired block-bootstrap tests."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import (
    annualization_parameters,
    bootstrap_sharpe,
    circular_block_bootstrap_indices,
    infer_period_days,
    sharpe_from_excess_returns,
    validate_period_days,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = [42, 123, 2026, 3407, 7777]


def period_days_from_return_frame(frame):
    """Read persisted durations, retaining an explicit legacy fallback."""
    if "period_days" in frame.columns:
        return (
            validate_period_days(frame["period_days"].to_numpy(), len(frame)),
            "saved_period_days",
        )
    if "date" not in frame.columns:
        raise ValueError(
            "strategy_period_returns.csv needs period_days (or date for legacy inference)."
        )
    return infer_period_days(frame["date"].to_numpy()), "legacy/inferred"


def validate_aligned_return_frames(left, right):
    """Ensure paired comparisons use identical dates and period durations."""
    if "date" in left.columns and "date" in right.columns:
        if not np.array_equal(left["date"].to_numpy(), right["date"].to_numpy()):
            raise ValueError("Paired return files do not contain identical dates.")
    left_days, left_source = period_days_from_return_frame(left)
    right_days, right_source = period_days_from_return_frame(right)
    if not np.allclose(left_days, right_days, rtol=0.0, atol=1e-12):
        raise ValueError("Paired return files do not contain identical period_days.")
    source = (
        "saved_period_days"
        if left_source == right_source == "saved_period_days"
        else "legacy/inferred"
    )
    return left_days, source


def classify_collapse(row):
    feasible = (
        row.feasibility_sum_error_max < 1e-5
        and row.feasibility_lower_violation_max == 0
        and row.feasibility_cap_violation_max < 1e-7
    )
    indicators = {
        "std_logits": row.logit_std > 0.01,
        "effective_assets": row.effective_assets_mean < 39,
        "turnover": row.turnover_mean > 0.005,
        "temporal_l1": row.adjacent_l1_mean > 0.01,
        "cosine": row.adjacent_cosine_mean < 0.999,
        "sensitivity": row.perturbation_l1_mean > 1e-4,
        "gradient": (
            np.isfinite(row.output_layer_gradient_norm)
            and row.output_layer_gradient_norm > 1e-10
        ),
    }
    if not feasible or not indicators["gradient"]:
        return "infeasible", indicators, feasible

    core_failures = sum(
        not indicators[key]
        for key in ("std_logits", "effective_assets", "cosine", "sensitivity")
    )
    secondary_failures = sum(not indicators[key] for key in ("turnover", "temporal_l1"))
    if core_failures >= 3:
        status = "clearly collapsed"
    elif core_failures or secondary_failures:
        status = "borderline"
    else:
        status = "non-collapsed"
    return status, indicators, feasible


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="constrained_st_temp05_multiseed")
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--block-length", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = ROOT / "outputs" / "runs" / args.run_id
    seed_results = pd.read_csv(run_dir / "transformer_seed_results.csv")

    rows = []
    for _, row in seed_results.iterrows():
        diagnostics = pd.read_csv(
            run_dir / f"{row.scenario}_seed_{row.seed}" / "train_diagnostics.csv"
        )
        best = diagnostics.iloc[diagnostics.validation_sharpe.idxmax()]
        status, indicators, feasible = classify_collapse(row)
        record = row.to_dict()
        record.update(
            {
                "validation_sharpe": best.validation_sharpe,
                "best_epoch": int(best.epoch),
                "collapse_status": status,
                "feasibility": feasible,
                **{
                    f"{key}_status": "pass" if value else "failed"
                    for key, value in indicators.items()
                },
            }
        )
        rows.append(record)

    detail = pd.DataFrame(rows)
    detail.to_csv(
        run_dir / "multiseed_seed_level_report.csv",
        index=False,
        encoding="utf-8-sig",
    )

    numeric_columns = [
        "validation_sharpe",
        "sharpe",
        "cumulative_return",
        "one_year_cumulative_return",
        "annual_return",
        "annual_volatility",
        "max_drawdown",
        "turnover",
        "logit_std",
        "maximum_weight",
        "hhi_mean",
        "effective_assets_mean",
        "binding_period_pct",
        "assets_at_cap_mean",
        "adjacent_l1_mean",
        "adjacent_cosine_mean",
        "perturbation_l1_mean",
        "feasibility_sum_error_max",
    ]
    # Older committed runs predate one_year_cumulative_return.  Preserve their
    # cumulative_return column and summarize optional newer fields when present.
    numeric_columns = [column for column in numeric_columns if column in detail]
    summary = detail.groupby("scenario")[numeric_columns].agg(
        ["mean", "std", "median", "min", "max"]
    )
    summary.columns = ["_".join(column) for column in summary.columns]
    summary = summary.reset_index()
    counts = (
        detail.groupby(["scenario", "collapse_status"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    summary.merge(counts, on="scenario").to_csv(
        run_dir / "multiseed_summary_with_collapse.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Direct paired circular block bootstrap on aligned test-period returns.
    bootstrap_rows = []
    risk_free = np.load(ROOT / "data" / "processed" / "RF_test.npy")
    for seed in args.seeds:
        base = pd.read_csv(
            run_dir / f"base_seed_{seed}" / "metrics" / "strategy_period_returns.csv"
        )
        cap20 = pd.read_csv(
            run_dir / f"cap20_seed_{seed}" / "metrics" / "strategy_period_returns.csv"
        )
        if len(cap20) != len(risk_free) or len(base) != len(risk_free):
            raise ValueError("Return files and RF_test.npy must have the same length.")
        period_days, period_days_source = validate_aligned_return_frames(cap20, base)
        elapsed_days, elapsed_years, periods_per_year = annualization_parameters(
            period_days, len(risk_free)
        )
        indices = circular_block_bootstrap_indices(
            len(risk_free),
            args.bootstrap_samples,
            args.block_length,
            seed,
        )
        comparisons = [("Cap20_minus_Base", "Transformer", "Transformer", cap20, base)]
        for target in ("Equal weight", "Buy and hold", "Inverse vol", "Markowitz"):
            comparisons.append(
                ("Cap20_vs_strategy", "Transformer", target, cap20, cap20)
            )

        for kind, left, right, left_data, right_data in comparisons:
            if left not in left_data or right not in right_data:
                continue
            left_returns = left_data[left].to_numpy() - risk_free
            right_returns = right_data[right].to_numpy() - risk_free
            difference = bootstrap_sharpe(
                left_returns, indices, periods_per_year=periods_per_year
            ) - bootstrap_sharpe(
                right_returns, indices, periods_per_year=periods_per_year
            )
            observed = sharpe_from_excess_returns(
                left_returns, periods_per_year
            ) - sharpe_from_excess_returns(right_returns, periods_per_year)
            lower, upper = np.quantile(difference, [0.025, 0.975])
            bootstrap_rows.append(
                {
                    "seed": seed,
                    "comparison_type": kind,
                    "comparison": f"{left} - {right}",
                    "point_sharpe_difference": observed,
                    "bootstrap_mean_difference": difference.mean(),
                    "ci_95_lower": lower,
                    "ci_95_upper": upper,
                    "significant_ci_excludes_zero": bool(lower > 0 or upper < 0),
                    "samples": args.bootstrap_samples,
                    "block_length": args.block_length,
                    "bootstrap_seed": seed,
                    "period_days_source": period_days_source,
                    "elapsed_days": elapsed_days,
                    "elapsed_years": elapsed_years,
                    "periods_per_year": periods_per_year,
                }
            )

    pd.DataFrame(bootstrap_rows).to_csv(
        run_dir / "paired_bootstrap_comparisons.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(
        detail[
            [
                "seed",
                "scenario",
                "validation_sharpe",
                "sharpe",
                "collapse_status",
                "binding_period_pct",
                "effective_assets_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
