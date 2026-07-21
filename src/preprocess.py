import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from project_paths import PROCESSED_DATA_DIR, RAW_DATA_DIR


# The 40-symbol universe listed in Table 5 of Chapter 3.
THESIS_STOCKS = [
    "تاصيكو",
    "هاي وب",
    "ثبهساز",
    "كرمان",
    "ثاميد",
    "وبصادر",
    "وبملت",
    "وتجارت",
    "وپارس",
    "وپاسار",
    "خبهمن",
    "خساپا",
    "خودرو",
    "خگستر",
    "وساپا",
    "وخارزم",
    "شستا",
    "وسپهر",
    "وغدير",
    "اعتماد",
    "افران",
    "پالايش",
    "امين يكم",
    "دارا يكم",
    "شبندر",
    "شتران",
    "شپنا",
    "فرابورس",
    "كالا",
    "فملي",
    "فولاد",
    "كوير",
    "تاپيكو",
    "فارس",
    "پارس",
    "غزر",
    "اخابر",
    "بركت",
    "سمگا",
    "گدنا",
]

FEATURE_COLS = [
    "retail_buyers_count",
    "institutional_buyers_count",
    "retail_sellers_count",
    "institutional_sellers_count",
    "retail_buy_volume",
    "institutional_buy_volume",
    "retail_sell_volume",
    "institutional_sell_volume",
    "retail_buy_value",
    "institutional_buy_value",
    "retail_sell_value",
    "institutional_sell_value",
    "retail_to_institutional_buy_ratio",
    "retail_buy_share_pct",
    "institutional_net_buy",
    "retail_net_buy",
    "retail_buy_per_capita",
    "retail_sell_per_capita",
    "institutional_buy_per_capita",
    "institutional_sell_per_capita",
    "retail_money_flow",
    "retail_power",
    "institutional_power",
    "low",
    "volume",
    "high",
    "close",
    "count",
    "value",
    "open",
    "range_pct",
    "momentum_5",
    "SMA_5",
    "inflation_rate",
    "interbank_rate",
    "gold_price",
    "usd_price",
    "tehran_stock_index",
]

MINMAX_COLS = [
    "retail_to_institutional_buy_ratio",
    "retail_buy_share_pct",
    "retail_power",
    "institutional_power",
    "range_pct",
]

LOOKBACK = 60
HORIZON = 5
REBALANCE_STRIDE = 5
MIN_DATE_COVERAGE = 0.80
RISK_FREE_DAY_COUNT_BASIS = 365.0

# End of Persian years 1402 and 1403 in the Gregorian calendar.
TRAIN_END = np.datetime64("2024-03-19")
VALIDATION_END = np.datetime64("2025-03-20")


def load_raw_dataset(csv_path: str) -> Tuple[pd.DataFrame, str]:
    df = pd.read_csv(csv_path)
    df.columns = [column.strip() for column in df.columns]

    date_col = next((c for c in df.columns if "date" in c.lower()), None)
    if date_col is None:
        raise ValueError("No date-like column found in dataset.")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values([date_col, "Stock"])
    if df.duplicated([date_col, "Stock"]).any():
        raise ValueError("Duplicate date-stock observations were found.")
    return df.reset_index(drop=True), date_col


def get_feature_and_target_columns(df: pd.DataFrame):
    feature_cols = [column for column in FEATURE_COLS if column in df.columns]
    missing = sorted(set(FEATURE_COLS) - set(feature_cols))
    if missing:
        raise ValueError(f"Missing expected feature columns: {missing}")

    lower_cols = {c.lower(): c for c in df.columns}
    target_col = next(
        (
            lower_cols[c]
            for c in ["stockreturn", "stock_return", "return", "ret", "dailyreturn"]
            if c in lower_cols
        ),
        None,
    )
    if target_col is None:
        raise ValueError("Could not find the return target column.")
    return feature_cols, target_col


def select_thesis_universe(df: pd.DataFrame, stock_col: str) -> pd.DataFrame:
    available = set(df[stock_col].unique())
    missing = [stock for stock in THESIS_STOCKS if stock not in available]
    if missing:
        raise ValueError(
            f"Stocks listed in Chapter 3 are missing from the dataset: {missing}"
        )
    return df[df[stock_col].isin(THESIS_STOCKS)].copy()


def filter_low_coverage_dates(
    df: pd.DataFrame,
    date_col: str,
    stock_col: str,
    min_coverage: float = MIN_DATE_COVERAGE,
) -> pd.DataFrame:
    minimum = int(np.ceil(min_coverage * len(THESIS_STOCKS)))
    counts = df.groupby(date_col)[stock_col].nunique()
    valid_dates = counts[counts >= minimum].index
    return df[df[date_col].isin(valid_dates)].copy()


def fit_clip_params(
    df: pd.DataFrame, cols: list, z_thresh: float = 3.0
) -> Dict[str, Tuple[float, float]]:
    params = {}
    for col in cols:
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        mean, std = np.nanmean(values), np.nanstd(values)
        if np.isfinite(std) and std > 0:
            params[col] = (mean - z_thresh * std, mean + z_thresh * std)
    return params


def apply_clip(
    df: pd.DataFrame, params: Dict[str, Tuple[float, float]]
) -> pd.DataFrame:
    result = df.copy()
    for col, (lower, upper) in params.items():
        result[col] = pd.to_numeric(result[col], errors="coerce").clip(lower, upper)
    return result


def fit_zscore_params(df: pd.DataFrame, cols: list) -> Dict[str, Tuple[float, float]]:
    params = {}
    for col in cols:
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        mean, std = np.nanmean(values), np.nanstd(values)
        params[col] = (mean, std if np.isfinite(std) and std > 0 else 1.0)
    return params


def fit_minmax_params(df: pd.DataFrame, cols: list) -> Dict[str, Tuple[float, float]]:
    params = {}
    for col in cols:
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        lower, upper = np.nanmin(values), np.nanmax(values)
        if not np.isfinite(upper - lower) or upper == lower:
            upper = lower + 1.0
        params[col] = (lower, upper)
    return params


def apply_scaling(
    df: pd.DataFrame,
    z_params: Dict[str, Tuple[float, float]],
    minmax_params: Dict[str, Tuple[float, float]],
) -> pd.DataFrame:
    result = df.copy()
    for col, (mean, std) in z_params.items():
        result[col] = (pd.to_numeric(result[col], errors="coerce") - mean) / std
    for col, (lower, upper) in minmax_params.items():
        result[col] = (pd.to_numeric(result[col], errors="coerce") - lower) / (
            upper - lower
        )
    return result


def compound_holding_period_returns(
    raw_dates: np.ndarray,
    raw_daily_returns: np.ndarray,
    decision_date: np.datetime64,
    target_end: np.datetime64,
):
    """Compound every raw return strictly after a decision through period end.

    The feature calendar may omit low-coverage dates.  Portfolio holdings still
    experience returns recorded on those intervening raw dates, so target
    construction must use the unfiltered raw calendar rather than five rows of
    the filtered feature calendar.
    """
    start = int(np.searchsorted(raw_dates, decision_date, side="right"))
    stop = int(np.searchsorted(raw_dates, target_end, side="right"))
    if start >= stop:
        raise ValueError("Holding period must contain at least one raw session.")
    period_returns = np.prod(1.0 + raw_daily_returns[start:stop], axis=0) - 1.0
    return period_returns, stop - start


def annual_rate_to_period_return(
    annual_rate_pct: float,
    period_days: int,
    day_count_basis: float = RISK_FREE_DAY_COUNT_BASIS,
) -> float:
    """Convert an annual percentage rate to an ACT/365 holding-period return."""
    if not np.isfinite(annual_rate_pct) or annual_rate_pct <= -100.0:
        raise ValueError("Annual risk-free rate must be finite and greater than -100%.")
    if period_days <= 0:
        raise ValueError("Holding-period calendar days must be positive.")
    return (1.0 + annual_rate_pct / 100.0) ** (period_days / day_count_basis) - 1.0


def build_rebalance_period_sequences(
    scaled_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    date_col: str,
    stock_col: str,
    feature_cols: list,
    target_col: str,
):
    """Build decisions on the high-coverage feature calendar.

    Inputs use the filtered high-coverage calendar in ``scaled_df``.  Each
    target is a continuously held rebalance period: all raw target-column
    returns in ``raw_df`` over ``(decision_date, target_end]`` are compounded,
    including returns on intervening low-coverage dates.
    """
    dates = np.array(sorted(scaled_df[date_col].unique()), dtype="datetime64[ns]")
    raw_dates = np.array(sorted(raw_df[date_col].unique()), dtype="datetime64[ns]")
    stocks = np.array(THESIS_STOCKS)
    if not np.isin(dates, raw_dates).all():
        raise ValueError("Every feature-calendar date must exist in the raw calendar.")

    feature_arrays = []
    for col in feature_cols:
        panel = scaled_df.pivot(index=date_col, columns=stock_col, values=col).reindex(
            index=dates, columns=stocks
        )
        # Suspended assets retain their most recent observable information.
        panel = panel.ffill().fillna(0.0)
        feature_arrays.append(panel.to_numpy(dtype=np.float32))
    features = np.stack(feature_arrays, axis=-1)  # (date, asset, feature)

    return_panel = raw_df.pivot(
        index=date_col, columns=stock_col, values=target_col
    ).reindex(index=raw_dates, columns=stocks)
    raw_daily_returns = return_panel.fillna(0.0).to_numpy(dtype=np.float64)

    annual_rf = (
        raw_df.groupby(date_col)["interbank_rate"]
        .first()
        .reindex(pd.to_datetime(raw_dates))
        .ffill()
        .to_numpy(dtype=np.float64)
    )
    if not np.isfinite(annual_rf).all():
        raise ValueError("Risk-free rate is unavailable on part of the raw calendar.")

    outputs = {
        split: {
            "X": [],
            "R": [],
            "RF": [],
            "dates": [],
            "decision_dates": [],
            "period_days": [],
            "raw_session_counts": [],
        }
        for split in ["train", "val", "test"]
    }

    for t in range(LOOKBACK, len(dates) - HORIZON + 1, REBALANCE_STRIDE):
        target_dates = dates[t : t + HORIZON]
        target_start, target_end = target_dates[0], target_dates[-1]
        decision_date = dates[t - 1]

        if target_end <= TRAIN_END:
            split = "train"
        elif target_start > TRAIN_END and target_end <= VALIDATION_END:
            split = "val"
        elif target_start > VALIDATION_END:
            split = "test"
        else:
            continue

        holding_period_returns, raw_session_count = compound_holding_period_returns(
            raw_dates,
            raw_daily_returns,
            decision_date,
            target_end,
        )
        period_days = int((target_end - decision_date) / np.timedelta64(1, "D"))
        decision_raw_index = int(np.searchsorted(raw_dates, decision_date))
        if raw_dates[decision_raw_index] != decision_date:
            raise ValueError("Decision date is missing from the raw calendar.")
        rf_period = annual_rate_to_period_return(
            annual_rf[decision_raw_index], period_days
        )

        outputs[split]["X"].append(features[t - LOOKBACK : t])
        outputs[split]["R"].append(holding_period_returns.astype(np.float32))
        outputs[split]["RF"].append(np.float32(rf_period))
        outputs[split]["dates"].append(target_end)
        outputs[split]["decision_dates"].append(decision_date)
        outputs[split]["period_days"].append(period_days)
        outputs[split]["raw_session_counts"].append(raw_session_count)

    result = {}
    for split, values in outputs.items():
        if not values["X"]:
            raise ValueError(f"No samples were created for split {split}.")
        result[split] = (
            np.stack(values["X"]),
            np.stack(values["R"]),
            np.asarray(values["RF"], dtype=np.float32),
            np.asarray(values["dates"], dtype="datetime64[ns]"),
            np.asarray(values["decision_dates"], dtype="datetime64[ns]"),
            np.asarray(values["period_days"], dtype=np.int32),
            np.asarray(values["raw_session_counts"], dtype=np.int32),
        )
    return result, stocks


def build_weekly_sequences(*args, **kwargs):
    """Compatibility alias for the historically named sequence builder."""
    return build_rebalance_period_sequences(*args, **kwargs)


def main():
    raw_df, date_col = load_raw_dataset(RAW_DATA_DIR / "dataset.csv")
    feature_cols, target_col = get_feature_and_target_columns(raw_df)
    stock_col = "Stock"

    raw_df = select_thesis_universe(raw_df, stock_col)
    original_dates = raw_df[date_col].nunique()
    feature_df = filter_low_coverage_dates(raw_df, date_col, stock_col)

    train_rows = feature_df[
        feature_df[date_col].to_numpy(dtype="datetime64[ns]") <= TRAIN_END
    ]
    clip_params = fit_clip_params(train_rows, feature_cols)
    clipped_train = apply_clip(train_rows, clip_params)

    minmax_cols = [c for c in MINMAX_COLS if c in feature_cols]
    zscore_cols = [c for c in feature_cols if c not in minmax_cols]
    z_params = fit_zscore_params(clipped_train, zscore_cols)
    minmax_params = fit_minmax_params(clipped_train, minmax_cols)

    clipped_full = apply_clip(feature_df, clip_params)
    scaled_df = apply_scaling(clipped_full, z_params, minmax_params)
    outputs, stocks = build_rebalance_period_sequences(
        scaled_df, raw_df, date_col, stock_col, feature_cols, target_col
    )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split, (
        x,
        r,
        rf,
        dates,
        decision_dates,
        period_days,
        raw_session_counts,
    ) in outputs.items():
        np.save(PROCESSED_DATA_DIR / f"X_{split}.npy", np.nan_to_num(x))
        np.save(PROCESSED_DATA_DIR / f"R_{split}.npy", np.nan_to_num(r))
        np.save(PROCESSED_DATA_DIR / f"RF_{split}.npy", np.nan_to_num(rf))
        np.save(PROCESSED_DATA_DIR / f"dates_{split}.npy", dates)
        np.save(PROCESSED_DATA_DIR / f"decision_dates_{split}.npy", decision_dates)
        np.save(PROCESSED_DATA_DIR / f"period_days_{split}.npy", period_days)
        np.save(
            PROCESSED_DATA_DIR / f"raw_session_counts_{split}.npy",
            raw_session_counts,
        )
    np.save(PROCESSED_DATA_DIR / "stocks.npy", stocks)
    np.save(PROCESSED_DATA_DIR / "features.npy", np.array(feature_cols))

    split_metadata = {}
    for split, values in outputs.items():
        _, _, _, dates, decision_dates, period_days, raw_session_counts = values
        split_metadata[split] = {
            "n_rebalance_periods": int(len(dates)),
            "first_decision_date": str(decision_dates.min()),
            "last_target_end": str(dates.max()),
            "period_calendar_days_min": int(period_days.min()),
            "period_calendar_days_max": int(period_days.max()),
            "raw_session_count_min": int(raw_session_counts.min()),
            "raw_session_count_max": int(raw_session_counts.max()),
        }

    metadata = {
        "return_definition": (
            "rebalance holding-period compounded simple return from every raw "
            "target-column observation in (decision_date, target_end]"
        ),
        "feature_calendar": (
            "raw dates with at least 80% coverage of the 40-asset universe"
        ),
        "lookback_high_coverage_sessions": LOOKBACK,
        "target_end_high_coverage_sessions_after_decision": HORIZON,
        "rebalance_stride_high_coverage_sessions": REBALANCE_STRIDE,
        "target_end_date_files": "dates_{split}.npy",
        "decision_date_files": "decision_dates_{split}.npy",
        "period_calendar_day_files": "period_days_{split}.npy",
        "raw_session_count_files": "raw_session_counts_{split}.npy",
        "missing_asset_return_treatment": (
            "zero on a raw asset-date with no target-column observation"
        ),
        "risk_free_return": {
            "annual_rate_column": "interbank_rate",
            "rate_as_of": "decision_date",
            "day_count_basis": "ACT/365",
            "formula": "(1 + annual_rate_pct / 100) ** (period_days / 365) - 1",
        },
        "train_end": str(TRAIN_END),
        "validation_end": str(VALIDATION_END),
        "n_assets": len(stocks),
        "n_features_per_asset": len(feature_cols),
        "stocks": stocks.tolist(),
        "features": feature_cols,
        "scaling": {
            "zscore": zscore_cols,
            "minmax": minmax_cols,
            "outlier_treatment": "train-fitted winsorization at +/-3 standard deviations",
        },
        "splits": split_metadata,
    }
    (PROCESSED_DATA_DIR / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"Feature-calendar dates retained: "
        f"{feature_df[date_col].nunique()} / {original_dates}"
    )
    print(f"Features per asset: {len(feature_cols)}")
    print(f"Assets from Chapter 3: {len(stocks)}")
    for split, (
        x,
        r,
        rf,
        dates,
        decision_dates,
        period_days,
        raw_session_counts,
    ) in outputs.items():
        print(
            f"{split:5s}: X={x.shape}, R={r.shape}, RF={rf.shape}, "
            f"decisions={decision_dates.min()}..{decision_dates.max()}, "
            f"target_end={dates.min()}..{dates.max()}, "
            f"calendar_days={period_days.min()}..{period_days.max()}, "
            f"raw_sessions={raw_session_counts.min()}..{raw_session_counts.max()}"
        )


if __name__ == "__main__":
    main()
