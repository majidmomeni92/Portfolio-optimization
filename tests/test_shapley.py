import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from explain import portfolio_coalition_value, portfolio_shapley
from aggregate_multiseed_shapley import (
    add_instability_columns,
    aggregate,
    attribution_magnitude_summary,
    rank_matrix,
)


class PortfolioShapleyTests(unittest.TestCase):
    def test_omitted_weight_is_cash_and_selected_weight_is_not_renormalized(self):
        weights = np.repeat([[0.2, 0.8]], 4, axis=0)
        returns = np.array([[0.10, -0.02], [-0.04, 0.03], [0.02, 0.01], [0.00, -0.01]])
        risk_free = np.array([0.01, 0.005, 0.0, 0.002])

        _, details = portfolio_coalition_value(
            weights,
            returns,
            risk_free,
            np.array([True, False]),
            return_details=True,
        )

        np.testing.assert_allclose(details["risky_weights"][:, 0], 0.2)
        np.testing.assert_allclose(details["risky_weights"][:, 1], 0.0)
        np.testing.assert_allclose(details["cash_weights"], 0.8)
        np.testing.assert_allclose(
            details["gross_returns"], 0.2 * returns[:, 0] + 0.8 * risk_free
        )

    def test_empty_coalition_is_risk_free_cash_with_zero_value(self):
        weights = np.repeat([[0.4, 0.6]], 4, axis=0)
        returns = np.array([[0.03, -0.01], [0.01, 0.02], [-0.02, 0.04], [0.05, 0.00]])
        risk_free = np.array([0.001, 0.002, 0.0015, 0.001])

        value, details = portfolio_coalition_value(
            weights,
            returns,
            risk_free,
            np.array([False, False]),
            transaction_cost=0.01,
            return_details=True,
        )

        self.assertAlmostEqual(value, 0.0, places=12)
        np.testing.assert_allclose(details["cash_weights"], 1.0)
        np.testing.assert_allclose(details["net_returns"], risk_free)
        np.testing.assert_allclose(details["turnover"], 0.0)

    def test_transaction_cost_uses_drift_adjusted_one_way_turnover(self):
        weights = np.repeat([[0.5, 0.5]], 3, axis=0)
        returns = np.array([[0.10, 0.0], [0.0, 0.0], [0.0, 0.0]])
        risk_free = np.zeros(3)
        transaction_cost = 0.01

        _, details = portfolio_coalition_value(
            weights,
            returns,
            risk_free,
            np.array([True, False]),
            transaction_cost=transaction_cost,
            return_details=True,
        )

        drifted_risky_weight = 0.55 / 1.05
        expected_turnover = 0.5 * (
            abs(0.5 - drifted_risky_weight) + abs(0.5 - (1.0 - drifted_risky_weight))
        )
        np.testing.assert_allclose(details["turnover"], [0.0, expected_turnover, 0.0])
        np.testing.assert_allclose(
            details["net_returns"],
            details["gross_returns"] - transaction_cost * details["turnover"],
        )

    def test_annualization_uses_period_days(self):
        weights = np.repeat([[0.6, 0.4]], 4, axis=0)
        returns = np.array([[0.03, -0.01], [-0.02, 0.04], [0.01, 0.00], [0.05, -0.03]])
        risk_free = np.zeros(4)
        mask = np.array([True, True])

        five_day = portfolio_coalition_value(
            weights, returns, risk_free, mask, period_days=5
        )
        ten_day = portfolio_coalition_value(
            weights, returns, risk_free, mask, period_days=10
        )
        _, details = portfolio_coalition_value(
            weights,
            returns,
            risk_free,
            mask,
            period_days=np.array([5.0, 7.0, 10.0, 8.0]),
            return_details=True,
        )

        self.assertAlmostEqual(five_day / ten_day, np.sqrt(2.0), places=10)
        self.assertAlmostEqual(details["periods_per_year"], 4 / (30.0 / 365.25))

    def test_permutation_values_sum_to_full_minus_cash_baseline(self):
        weights = np.array(
            [[0.2, 0.3, 0.5], [0.25, 0.25, 0.5], [0.3, 0.3, 0.4], [0.2, 0.4, 0.4]]
        )
        returns = np.array(
            [
                [0.02, 0.00, -0.01],
                [-0.01, 0.03, 0.02],
                [0.04, -0.02, 0.01],
                [0.00, 0.01, 0.03],
            ]
        )
        risk_free = np.full(4, 0.001)
        kwargs = {
            "transaction_cost": 0.001,
            "period_days": 5,
            "days_per_year": 252,
        }

        values, metadata = portfolio_shapley(
            weights,
            returns,
            risk_free,
            permutations=17,
            seed=7,
            return_metadata=True,
            **kwargs,
        )
        empty = portfolio_coalition_value(
            weights, returns, risk_free, np.zeros(3, dtype=bool), **kwargs
        )
        full = portfolio_coalition_value(
            weights, returns, risk_free, np.ones(3, dtype=bool), **kwargs
        )

        self.assertAlmostEqual(values.sum(), full - empty, places=10)
        self.assertIn("100% cash", metadata["baseline"])
        self.assertAlmostEqual(metadata["periods_per_year"], 252 / 5)


class AttributionAggregationTests(unittest.TestCase):
    def test_output_uses_magnitude_and_rank_instability_not_signed_mean(self):
        seed_values = {
            1: np.array([[0.2, -0.2], [0.1, -0.1]]),
            2: np.array([[0.3, -0.3], [0.05, -0.05]]),
            3: np.array([[0.1, -0.1], [0.2, -0.2]]),
        }
        frames = {
            seed: attribution_magnitude_summary(
                pd.DataFrame(values, index=["feature_a", "feature_b"]),
                "feature",
            )
            for seed, values in seed_values.items()
        }
        summary, wide = aggregate(
            frames, "feature", "mean_abs_shapley", "mean_abs_shapley"
        )
        ranks = rank_matrix(frames, "feature", "mean_abs_shapley")
        summary = add_instability_columns(summary, "feature", wide, ranks)

        self.assertIn("mean_abs_shapley_cv", summary.columns)
        self.assertIn("rank_std", summary.columns)
        self.assertFalse(any("signed" in column for column in summary.columns))


if __name__ == "__main__":
    unittest.main()
