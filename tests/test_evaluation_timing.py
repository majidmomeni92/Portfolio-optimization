import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evaluate import (
    annualization_parameters,
    bootstrap_sharpe,
    load_period_days,
    metrics,
    sharpe_from_excess_returns,
    strategy_returns,
    trailing_one_year_cumulative_return,
)
from finalize_multiseed_constrained_analysis import validate_aligned_return_frames


class EvaluationTimingTests(unittest.TestCase):
    def test_strategy_turnover_uses_post_return_drift(self):
        weights = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64)
        asset_returns = np.array([[0.10, 0.00], [0.00, 0.00]], dtype=np.float64)

        net_returns, turnover = strategy_returns(
            weights, asset_returns, transaction_cost=0.0
        )

        drifted = np.array([0.55, 0.50]) / 1.05
        expected_turnover = 0.5 * np.abs(weights[1] - drifted).sum()
        np.testing.assert_allclose(net_returns, [0.05, 0.0])
        np.testing.assert_allclose(turnover, [0.0, expected_turnover])

    def test_metrics_use_calendar_time_excess_volatility_and_initial_wealth(self):
        period_returns = np.array([-0.10, 0.20])
        risk_free = np.array([0.01, 0.02])
        turnover = np.zeros(2)
        period_days = np.array([30.0, 60.0])

        values = metrics(period_returns, risk_free, turnover, period_days)
        elapsed_days, elapsed_years, periods_per_year = annualization_parameters(
            period_days
        )
        excess = period_returns - risk_free

        self.assertEqual(elapsed_days, 90.0)
        self.assertAlmostEqual(elapsed_years, 90.0 / 365.25)
        self.assertAlmostEqual(periods_per_year, 2.0 / (90.0 / 365.25))
        self.assertAlmostEqual(values["cumulative_return"], 0.08)
        self.assertAlmostEqual(
            values["annual_return"], 1.08 ** (1.0 / elapsed_years) - 1.0
        )
        self.assertAlmostEqual(values["max_drawdown"], -0.10)
        self.assertAlmostEqual(
            values["sharpe"],
            sharpe_from_excess_returns(excess, periods_per_year),
        )
        self.assertTrue(np.isnan(values["one_year_cumulative_return"]))

    def test_one_year_return_prorates_only_the_boundary_period(self):
        period_returns = np.array([0.10, 0.20])
        period_days = np.array([200.0, 200.0])
        expected = 1.20 * 1.10 ** ((365.25 - 200.0) / 200.0) - 1.0
        self.assertAlmostEqual(
            trailing_one_year_cumulative_return(period_returns, period_days),
            expected,
        )

    def test_bootstrap_sharpe_uses_supplied_periods_per_year(self):
        excess = np.array([0.01, 0.02, -0.005])
        indices = np.array([[0, 1, 2], [2, 1, 0]])
        periods_per_year = 10.0
        expected = sharpe_from_excess_returns(excess[indices], periods_per_year, axis=1)
        np.testing.assert_allclose(
            bootstrap_sharpe(excess, indices, periods_per_year), expected
        )

    def test_finalize_prefers_saved_aligned_period_days(self):
        left = pd.DataFrame(
            {
                "date": ["2025-01-07", "2025-01-15"],
                "period_days": [7.0, 8.0],
                "Transformer": [0.01, 0.02],
            }
        )
        right = left.copy()

        period_days, source = validate_aligned_return_frames(left, right)

        np.testing.assert_allclose(period_days, [7.0, 8.0])
        self.assertEqual(source, "saved_period_days")

    def test_evaluate_prefers_exact_saved_period_days(self):
        dates = np.array(["2025-01-10", "2025-01-17"], dtype="datetime64[D]")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "period_days_test.npy"
            np.save(path, np.array([10, 7], dtype=np.int32))

            period_days, source = load_period_days(dates, path)

        np.testing.assert_allclose(period_days, [10.0, 7.0])
        self.assertEqual(source, "saved_period_days")


if __name__ == "__main__":
    unittest.main()
