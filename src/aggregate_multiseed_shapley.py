"""Aggregate Cap20 Shapley outputs across seeds and create stability figures."""

import argparse
from pathlib import Path
import json
import warnings

import arabic_reshaper
from bidi.algorithm import get_display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluate import DAYS_PER_YEAR, load_checkpoint, load_period_days, model_weights
from explain import model_outputs, portfolio_coalition_value
from project_paths import PROCESSED_DATA_DIR


ROOT = Path(__file__).resolve().parents[1]
RUN = None
OUT = None
FIG = None
SEEDS = None


# Prefer a Persian-capable font so reshaped RTL labels render with real glyphs
# instead of disconnected / boxed characters.  DejaVu Sans has no Persian
# coverage, which is why the earlier figures showed broken Persian text.
for _persian_font in ("Tahoma", "B Nazanin", "Nazanin", "Vazirmatn"):
    if any(
        _f.name == _persian_font
        for _f in plt.matplotlib.font_manager.fontManager.ttflist
    ):
        PERSIAN_FONT = _persian_font
        break
else:
    PERSIAN_FONT = "DejaVu Sans"


def rtl(x):
    return get_display(arabic_reshaper.reshape(str(x)))


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=300, bbox_inches="tight")
    plt.close()


def rank_matrix(frames, key, value):
    return pd.DataFrame(
        {s: f.set_index(key)[value].rank(ascending=False) for s, f in frames.items()}
    )


def corr_matrix(ranks):
    return ranks.corr(method="spearman")


def aggregate(frames, key, value, prefix, include_sign=False):
    wide = pd.DataFrame({s: f.set_index(key)[value] for s, f in frames.items()})
    columns = {
        key: wide.index,
        f"{prefix}_mean": wide.mean(axis=1),
        f"{prefix}_std": wide.std(axis=1, ddof=1),
        f"{prefix}_median": wide.median(axis=1),
    }
    if include_sign:
        columns.update(
            {
                "positive_seed_fraction": (wide > 0).mean(axis=1),
                "negative_seed_fraction": (wide < 0).mean(axis=1),
            }
        )
    out = pd.DataFrame(columns).reset_index(drop=True)
    return out, wide


def attribution_magnitude_summary(values, key):
    """Summarize redistribution magnitude across portfolio-output assets."""
    return pd.DataFrame(
        {
            key: values.index,
            "mean_abs_shapley": values.abs().mean(axis=1).to_numpy(),
            "max_abs_shapley": values.abs().max(axis=1).to_numpy(),
            "asset_attribution_dispersion": values.std(axis=1, ddof=0).to_numpy(),
        }
    )


def add_instability_columns(summary, key, magnitude_wide, ranks):
    """Add scale and rank instability without using degenerate signed means."""
    summary = summary.set_index(key)
    denominator = summary["mean_abs_shapley_mean"].abs().replace(0.0, np.nan)
    summary["mean_abs_shapley_cv"] = summary["mean_abs_shapley_std"] / denominator
    summary["rank_mean"] = ranks.mean(axis=1)
    summary["rank_std"] = ranks.std(axis=1, ddof=1)
    summary["rank_range"] = ranks.max(axis=1) - ranks.min(axis=1)
    summary["magnitude_seed_count"] = magnitude_wide.notna().sum(axis=1)
    return summary.reset_index()


def main():
    global RUN, OUT, FIG, SEEDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="constrained_st_temp05_multiseed")
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[42, 123, 2026, 3407, 7777]
    )
    args = parser.parse_args()
    RUN = ROOT / "outputs" / "runs" / args.run_id
    OUT = RUN / "shapley_multiseed"
    FIG = OUT / "figures"
    SEEDS = args.seeds
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.family": PERSIAN_FONT, "font.size": 10, "axes.unicode_minus": False}
    )

    feature, temporal, portfolio, feature_asset, temporal_asset = {}, {}, {}, {}, {}
    explanation_metadata = {}
    for seed in SEEDS:
        d = RUN / f"cap20_seed_{seed}/explanations"
        feature_asset[seed] = pd.read_csv(d / "feature_asset_shapley.csv", index_col=0)
        # Recompute magnitude-only summaries from the signed feature-by-asset
        # matrix.  This deliberately ignores legacy signed_mean_shapley fields:
        # their across-output mean is constrained to zero by sum(weights)=1.
        feature[seed] = attribution_magnitude_summary(feature_asset[seed], "feature")

        temporal_frame = pd.read_csv(d / "temporal_window_shapley.csv").drop(
            columns=["signed_mean_shapley"], errors="ignore"
        )
        temporal_asset_path = d / "temporal_asset_shapley.csv"
        if temporal_asset_path.exists():
            temporal_asset[seed] = pd.read_csv(temporal_asset_path, index_col=0)
            temporal_frame = attribution_magnitude_summary(
                temporal_asset[seed], "window"
            )
        else:
            # Backward-compatible input path for legacy explanation folders.
            # Only the defensible mean-absolute column is retained.
            temporal_frame = temporal_frame[
                [c for c in ["window", "mean_abs_shapley"] if c in temporal_frame]
            ]
        temporal[seed] = temporal_frame
        portfolio[seed] = pd.read_csv(d / "portfolio_shapley.csv")
        metadata_path = d / "explanation_metadata.json"
        if metadata_path.exists():
            explanation_metadata[seed] = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
        else:
            explanation_metadata[seed] = {
                "schema_version": 1,
                "legacy": True,
                "warning": (
                    "No explanation metadata was found. Feature magnitudes can "
                    "be recovered from the feature-asset matrix, but portfolio "
                    "values may use the obsolete renormalized-coalition game."
                ),
            }
            warnings.warn(
                f"Seed {seed} has legacy Shapley outputs without method metadata.",
                RuntimeWarning,
            )

    f_abs, f_abs_wide = aggregate(
        feature, "feature", "mean_abs_shapley", "mean_abs_shapley"
    )
    f_dispersion, _ = aggregate(
        feature,
        "feature",
        "asset_attribution_dispersion",
        "asset_attribution_dispersion",
    )
    f_maximum, _ = aggregate(feature, "feature", "max_abs_shapley", "max_abs_shapley")
    f = f_abs.merge(f_dispersion, on="feature").merge(f_maximum, on="feature")

    t_abs, t_abs_wide = aggregate(
        temporal, "window", "mean_abs_shapley", "mean_abs_shapley"
    )
    t = t_abs
    if all("asset_attribution_dispersion" in frame for frame in temporal.values()):
        t_dispersion, _ = aggregate(
            temporal,
            "window",
            "asset_attribution_dispersion",
            "asset_attribution_dispersion",
        )
        t_maximum, _ = aggregate(
            temporal, "window", "max_abs_shapley", "max_abs_shapley"
        )
        t = t.merge(t_dispersion, on="window").merge(t_maximum, on="window")

    a, a_wide = aggregate(
        portfolio,
        "stock",
        "portfolio_shapley",
        "portfolio_shapley",
        include_sign=True,
    )

    franks = rank_matrix(feature, "feature", "mean_abs_shapley")
    tranks = rank_matrix(temporal, "window", "mean_abs_shapley")
    aranks = rank_matrix(portfolio, "stock", "portfolio_shapley")
    fcorr, acorr = corr_matrix(franks), corr_matrix(aranks)
    f = add_instability_columns(f, "feature", f_abs_wide, franks)
    t = add_instability_columns(t, "window", t_abs_wide, tranks)
    a = a.set_index("stock")
    a["rank_mean"] = aranks.mean(axis=1)
    a["rank_std"] = aranks.std(axis=1, ddof=1)
    a["rank_range"] = aranks.max(axis=1) - aranks.min(axis=1)
    a = a.reset_index()
    f.to_csv(
        OUT / "feature_shapley_multiseed_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    f.sort_values("mean_abs_shapley_mean", ascending=False).to_csv(
        OUT / "feature_importance_instability.csv",
        index=False,
        encoding="utf-8-sig",
    )
    t.to_csv(
        OUT / "temporal_shapley_multiseed_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    a.to_csv(
        OUT / "portfolio_shapley_multiseed_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    fcorr.to_csv(OUT / "feature_rank_spearman.csv", encoding="utf-8-sig")
    acorr.to_csv(OUT / "portfolio_rank_spearman.csv", encoding="utf-8-sig")

    # Efficiency/additivity diagnostics.
    x_test = np.load(PROCESSED_DATA_DIR / "X_test.npy")
    x_train = np.load(PROCESSED_DATA_DIR / "X_train.npy")
    r_test = np.load(PROCESSED_DATA_DIR / "R_test.npy")
    rf = np.load(PROCESSED_DATA_DIR / "RF_test.npy")
    dates_test = np.load(PROCESSED_DATA_DIR / "dates_test.npy")
    default_period_days, default_period_days_source = load_period_days(
        dates_test, PROCESSED_DATA_DIR / "period_days_test.npy"
    )
    baseline_feature = x_train.mean(axis=(0, 1, 2))
    baseline_sample = np.broadcast_to(baseline_feature, x_test[-1].shape).copy()
    diagnostics = []
    weights_by_seed = {}
    for seed in SEEDS:
        ck = ROOT / f"models/checkpoints/{args.run_id}/cap20_seed_{seed}/transformer.pt"
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, checkpoint = load_checkpoint(str(ck), device)
        actual = model_outputs(model, x_test[-1:], device)[0]
        base = model_outputs(model, baseline_sample[None, ...], device)[0]
        contrib = feature_asset[seed].to_numpy()
        feature_residual = (actual - base) - contrib.sum(axis=0)
        weights = model_weights(model, x_test, device)
        weights_by_seed[seed] = weights
        portfolio_method = explanation_metadata[seed].get("portfolio_shapley", {})
        transaction_cost = float(
            portfolio_method.get(
                "transaction_cost", checkpoint.get("transaction_cost", 0.0)
            )
        )
        period_days = np.asarray(
            portfolio_method.get("period_days", default_period_days),
            dtype=np.float64,
        )
        if period_days.ndim == 0:
            period_days = np.full(len(r_test), float(period_days), dtype=np.float64)
        days_per_year = float(
            portfolio_method.get(
                "days_per_year",
                portfolio_method.get("trading_days_per_year", DAYS_PER_YEAR),
            )
        )
        empty_value = portfolio_coalition_value(
            weights,
            r_test,
            rf,
            np.zeros(r_test.shape[1], dtype=bool),
            transaction_cost=transaction_cost,
            period_days=period_days,
            days_per_year=days_per_year,
        )
        full_value = portfolio_coalition_value(
            weights,
            r_test,
            rf,
            np.ones(r_test.shape[1], dtype=bool),
            transaction_cost=transaction_cost,
            period_days=period_days,
            days_per_year=days_per_year,
        )
        efficiency_target = full_value - empty_value
        portfolio_sum = portfolio[seed].portfolio_shapley.sum()
        diagnostics.append(
            {
                "seed": seed,
                "feature_efficiency_max_abs_residual": float(
                    np.abs(feature_residual).max()
                ),
                "feature_efficiency_mean_abs_residual": float(
                    np.abs(feature_residual).mean()
                ),
                "portfolio_empty_coalition_value": float(empty_value),
                "portfolio_full_coalition_value": float(full_value),
                "portfolio_efficiency_target_v_full_minus_v_empty": float(
                    efficiency_target
                ),
                "portfolio_shapley_sum": float(portfolio_sum),
                "portfolio_efficiency_abs_residual": float(
                    abs(efficiency_target - portfolio_sum)
                ),
                "portfolio_method_version": portfolio_method.get(
                    "method_version", "legacy_or_unknown"
                ),
                "portfolio_transaction_cost": transaction_cost,
                "portfolio_period_days_source": portfolio_method.get(
                    "period_days_source", default_period_days_source
                ),
                "portfolio_period_days_min": float(period_days.min()),
                "portfolio_period_days_max": float(period_days.max()),
                "portfolio_elapsed_days": float(period_days.sum()),
                "portfolio_periods_per_year": len(period_days)
                / (float(period_days.sum()) / days_per_year),
            }
        )
    pd.DataFrame(diagnostics).to_csv(
        OUT / "shapley_efficiency_diagnostics.csv", index=False, encoding="utf-8-sig"
    )

    # Figure 1: top feature importance with across-seed uncertainty.
    top = f.nlargest(15, "mean_abs_shapley_mean").sort_values("mean_abs_shapley_mean")
    plt.figure(figsize=(9.0, 6.2))
    plt.barh(
        [rtl(x) for x in top.feature],
        top.mean_abs_shapley_mean,
        xerr=top.mean_abs_shapley_std,
        color="#4472C4",
        alpha=0.9,
        capsize=3,
    )
    plt.xlabel("Mean absolute local Shapley value (mean ± SD across seeds)")
    plt.grid(axis="x", alpha=0.25)
    save("shapley_1_feature_importance_multiseed.png")

    # Figure 2: feature rank stability heatmap.
    plt.figure(figsize=(6.0, 5.1))
    im = plt.imshow(fcorr, vmin=-1, vmax=1, cmap="RdBu_r")
    plt.colorbar(im, label="Spearman rank correlation")
    plt.xticks(range(len(SEEDS)), SEEDS)
    plt.yticks(range(len(SEEDS)), SEEDS)
    for i in range(len(SEEDS)):
        for j in range(len(SEEDS)):
            plt.text(
                j, i, f"{fcorr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9
            )
    plt.xlabel("Seed")
    plt.ylabel("Seed")
    save("shapley_2_feature_rank_stability.png")

    # Figure 3: temporal importance profile.
    order = sorted(t.window, key=lambda z: int(str(z).split("_")[1]))
    tt = t.set_index("window").loc[order]
    x = np.arange(len(tt))
    plt.figure(figsize=(8.2, 4.7))
    plt.errorbar(
        x,
        tt.mean_abs_shapley_mean,
        yerr=tt.mean_abs_shapley_std,
        marker="o",
        linewidth=2,
        capsize=4,
        color="#70AD47",
    )
    plt.xticks(x, [v.replace("days_", "") for v in order])
    plt.xlabel("Lookback-day window")
    plt.ylabel("Mean absolute local Shapley value")
    plt.grid(alpha=0.25)
    save("shapley_3_temporal_profile_multiseed.png")

    # Figure 4: portfolio-level contributions with uncertainty and sign.
    shown = (
        pd.concat(
            [
                a.nlargest(10, "portfolio_shapley_mean"),
                a.nsmallest(8, "portfolio_shapley_mean"),
            ]
        )
        .drop_duplicates("stock")
        .sort_values("portfolio_shapley_mean")
    )
    colors = np.where(shown.portfolio_shapley_mean >= 0, "#2F5597", "#C0504D")
    plt.figure(figsize=(9.0, 6.5))
    plt.barh(
        [rtl(x) for x in shown.stock],
        shown.portfolio_shapley_mean,
        xerr=shown.portfolio_shapley_std,
        color=colors,
        capsize=3,
    )
    plt.axvline(0, color="black", lw=0.8)
    plt.xlabel("Portfolio-level Shapley contribution (mean ± SD across seeds)")
    plt.grid(axis="x", alpha=0.25)
    save("shapley_4_portfolio_contributions_multiseed.png")

    # Figure 5: asset rank stability.
    plt.figure(figsize=(6.0, 5.1))
    im = plt.imshow(acorr, vmin=-1, vmax=1, cmap="RdBu_r")
    plt.colorbar(im, label="Spearman rank correlation")
    plt.xticks(range(len(SEEDS)), SEEDS)
    plt.yticks(range(len(SEEDS)), SEEDS)
    for i in range(len(SEEDS)):
        for j in range(len(SEEDS)):
            plt.text(
                j, i, f"{acorr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9
            )
    plt.xlabel("Seed")
    plt.ylabel("Seed")
    save("shapley_5_asset_rank_stability.png")

    # Figure 6: mean portfolio weight versus mean portfolio Shapley.
    stocks = np.load(PROCESSED_DATA_DIR / "stocks.npy")
    mean_weight = np.mean([w.mean(axis=0) for w in weights_by_seed.values()], axis=0)
    weight_df = pd.DataFrame({"stock": stocks, "mean_weight": mean_weight})
    scatter = a.merge(weight_df, on="stock")
    scatter.to_csv(
        OUT / "portfolio_shapley_vs_weight.csv", index=False, encoding="utf-8-sig"
    )
    plt.figure(figsize=(7.2, 5.3))
    plt.scatter(
        scatter.mean_weight,
        scatter.portfolio_shapley_mean,
        s=45,
        alpha=0.75,
        color="#5B9BD5",
    )
    for _, row in scatter.nlargest(6, "mean_weight").iterrows():
        right_side = row.mean_weight > scatter.mean_weight.quantile(0.85)
        plt.annotate(
            rtl(row.stock),
            (row.mean_weight, row.portfolio_shapley_mean),
            fontsize=8,
            xytext=(-5 if right_side else 4, 4),
            ha="right" if right_side else "left",
            textcoords="offset points",
        )
    plt.axhline(0, color="black", lw=0.7)
    plt.xlabel("Mean Cap20 portfolio weight")
    plt.ylabel("Mean portfolio Shapley contribution")
    plt.margins(x=0.10, y=0.10)
    plt.grid(alpha=0.25)
    save("shapley_6_contribution_vs_weight.png")

    # Figure 7: top-feature × asset mean signed attribution heatmap.
    top_features = f.nlargest(12, "mean_abs_shapley_mean").feature.tolist()
    mean_fa = sum(df.loc[top_features] for df in feature_asset.values()) / len(SEEDS)
    top_assets = mean_fa.abs().sum(axis=0).nlargest(12).index
    h = mean_fa.loc[top_features, top_assets]
    vmax = np.quantile(np.abs(h.to_numpy()), 0.98)
    plt.figure(figsize=(11.0, 6.6))
    im = plt.imshow(h.to_numpy(), aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    plt.colorbar(im, label="Mean signed local Shapley attribution")
    plt.xticks(
        range(len(top_assets)), [rtl(x) for x in top_assets], rotation=45, ha="right"
    )
    plt.yticks(range(len(top_features)), [rtl(x) for x in top_features])
    save("shapley_7_feature_asset_heatmap.png")

    # Figure 8: magnitude versus two defensible across-seed instability views.
    # Rank SD is meaningful for nonnegative feature magnitudes; unlike the old
    # across-output signed mean, it is not forced to zero by the simplex output.
    q = f.set_index("feature").nlargest(20, "mean_abs_shapley_mean")
    plt.figure(figsize=(7.4, 5.4))
    sc = plt.scatter(
        q.mean_abs_shapley_mean,
        q.mean_abs_shapley_std,
        c=q.rank_std,
        cmap="viridis",
        s=70,
    )
    plt.colorbar(sc, label="Across-seed feature-rank SD")
    for name, row in q.nlargest(5, "mean_abs_shapley_mean").iterrows():
        right_side = row.mean_abs_shapley_mean > q.mean_abs_shapley_mean.quantile(0.75)
        plt.annotate(
            rtl(name),
            (row.mean_abs_shapley_mean, row.mean_abs_shapley_std),
            fontsize=7,
            xytext=(-5 if right_side else 4, 5),
            ha="right" if right_side else "left",
            textcoords="offset points",
        )
    plt.xlabel("Mean absolute Shapley value")
    plt.ylabel("Across-seed SD")
    plt.margins(x=0.14, y=0.12)
    plt.grid(alpha=0.25)
    save("shapley_8_importance_vs_instability.png")

    report = {
        "portfolio_method_status": (
            "corrected_cash_baseline_v2"
            if all(
                metadata.get("portfolio_shapley", {}).get("method_version") == 2
                for metadata in explanation_metadata.values()
            )
            else "legacy_or_mixed_inputs_recompute_required"
        ),
        "legacy_or_unknown_portfolio_seeds": [
            int(seed)
            for seed, metadata in explanation_metadata.items()
            if metadata.get("portfolio_shapley", {}).get("method_version") != 2
        ],
        "feature_rank_spearman_offdiag_mean": float(
            fcorr.to_numpy()[~np.eye(len(SEEDS), dtype=bool)].mean()
        ),
        "portfolio_rank_spearman_offdiag_mean": float(
            acorr.to_numpy()[~np.eye(len(SEEDS), dtype=bool)].mean()
        ),
        "top_features": f.nlargest(10, "mean_abs_shapley_mean")[
            [
                "feature",
                "mean_abs_shapley_mean",
                "mean_abs_shapley_std",
                "mean_abs_shapley_cv",
                "rank_std",
            ]
        ].to_dict("records"),
        "top_positive_assets": a.nlargest(8, "portfolio_shapley_mean")[
            [
                "stock",
                "portfolio_shapley_mean",
                "portfolio_shapley_std",
                "positive_seed_fraction",
            ]
        ].to_dict("records"),
        "top_negative_assets": a.nsmallest(8, "portfolio_shapley_mean")[
            [
                "stock",
                "portfolio_shapley_mean",
                "portfolio_shapley_std",
                "negative_seed_fraction",
            ]
        ].to_dict("records"),
    }
    (OUT / "shapley_multiseed_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    aggregate_metadata = {
        "schema_version": 2,
        "input_attribution_baseline": (
            "per-feature training-distribution mean broadcast to the final "
            "test sample; signed values are reported only at output-asset level"
        ),
        "portfolio_baseline": (
            "empty coalition is explicit 100% cash earning period RF, so "
            "v(empty)=0; selected risky weights are never renormalized"
        ),
        "portfolio_value_function": (
            "calendar-time-annualized Sharpe of net excess returns after "
            "drift-adjusted one-way turnover and transaction cost"
        ),
        "feature_summary": (
            "mean/max absolute asset-level attribution and asset-output "
            "dispersion; no across-output signed mean or direction consistency"
        ),
        "instability": {
            "magnitude_sd": "sample SD of mean absolute attribution across seeds",
            "magnitude_cv": "magnitude SD divided by mean magnitude",
            "rank_sd": "sample SD of within-seed magnitude ranks",
        },
        "source_explanation_metadata": {
            str(seed): metadata for seed, metadata in explanation_metadata.items()
        },
    }
    (OUT / "shapley_multiseed_metadata.json").write_text(
        json.dumps(aggregate_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
