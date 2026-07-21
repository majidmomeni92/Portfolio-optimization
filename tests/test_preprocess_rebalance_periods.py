import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocess import (
    RISK_FREE_DAY_COUNT_BASIS,
    annual_rate_to_period_return,
    build_rebalance_period_sequences,
    compound_holding_period_returns,
    filter_low_coverage_dates,
    get_feature_and_target_columns,
    load_raw_dataset,
    select_thesis_universe,
)
from project_paths import RAW_DATA_DIR


class RebalancePeriodPreprocessingTests(unittest.TestCase):
    def test_compounds_every_raw_return_after_decision(self):
        raw_dates = np.arange(
            np.datetime64("2025-01-01"),
            np.datetime64("2025-01-08"),
            dtype="datetime64[D]",
        ).astype("datetime64[ns]")
        daily_returns = np.zeros((len(raw_dates), 2), dtype=np.float64)
        daily_returns[0, 0] = 0.50  # The decision-date return must be excluded.
        daily_returns[1, 0] = 0.10
        daily_returns[3, 0] = 0.20
        daily_returns[5, 1] = -0.10

        result, raw_session_count = compound_holding_period_returns(
            raw_dates,
            daily_returns,
            decision_date=raw_dates[0],
            target_end=raw_dates[-1],
        )

        np.testing.assert_allclose(result, [0.32, -0.10], atol=1e-12)
        self.assertEqual(raw_session_count, 6)

    def test_risk_free_return_uses_actual_calendar_days(self):
        result = annual_rate_to_period_return(20.0, period_days=14)
        expected = (1.0 + 0.20) ** (14.0 / RISK_FREE_DAY_COUNT_BASIS) - 1.0
        self.assertAlmostEqual(result, expected, places=15)

    def test_real_data_preserves_splits_and_includes_intervening_raw_dates(self):
        raw_df, date_col = load_raw_dataset(RAW_DATA_DIR / "dataset.csv")
        _, target_col = get_feature_and_target_columns(raw_df)
        raw_df = select_thesis_universe(raw_df, "Stock")
        feature_df = filter_low_coverage_dates(raw_df, date_col, "Stock")

        outputs, stocks = build_rebalance_period_sequences(
            feature_df,
            raw_df,
            date_col,
            "Stock",
            ["close"],
            target_col,
        )

        expected_counts = {"train": 133, "val": 45, "test": 37}
        for split, expected_count in expected_counts.items():
            x, r, rf, dates, decisions, period_days, raw_sessions = outputs[split]
            self.assertEqual(x.shape, (expected_count, 60, len(stocks), 1))
            self.assertEqual(r.shape, (expected_count, len(stocks)))
            self.assertEqual(rf.shape, (expected_count,))
            self.assertEqual(dates.shape, (expected_count,))
            self.assertEqual(decisions.shape, (expected_count,))
            self.assertEqual(period_days.shape, (expected_count,))
            self.assertEqual(raw_sessions.shape, (expected_count,))

        _, test_returns, test_rf, test_dates, decisions, period_days, raw_sessions = (
            outputs["test"]
        )
        decision_date = np.datetime64("2025-07-20", "ns")
        sample_index = int(np.flatnonzero(decisions == decision_date)[0])
        target_end = np.datetime64("2025-08-03", "ns")

        self.assertEqual(test_dates[sample_index], target_end)
        self.assertEqual(period_days[sample_index], 14)
        self.assertEqual(raw_sessions[sample_index], 10)

        period_rows = raw_df[
            (raw_df[date_col].to_numpy(dtype="datetime64[ns]") > decision_date)
            & (raw_df[date_col].to_numpy(dtype="datetime64[ns]") <= target_end)
        ]
        expected_returns = (
            period_rows.pivot(index=date_col, columns="Stock", values=target_col)
            .reindex(columns=stocks)
            .fillna(0.0)
            .add(1.0)
            .prod(axis=0)
            .sub(1.0)
            .to_numpy()
        )
        np.testing.assert_allclose(
            test_returns[sample_index], expected_returns, rtol=1e-6, atol=1e-7
        )

        annual_rate = raw_df.loc[
            raw_df[date_col] == pd.Timestamp(decision_date), "interbank_rate"
        ].iloc[0]
        expected_rf = annual_rate_to_period_return(annual_rate, 14)
        self.assertAlmostEqual(float(test_rf[sample_index]), expected_rf, places=7)


if __name__ == "__main__":
    unittest.main()
