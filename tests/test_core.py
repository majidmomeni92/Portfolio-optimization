import sys
import unittest
from pathlib import Path

import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baseline_models import RecurrentPortfolioModel
from evaluate import (
    buy_and_hold_weights,
    circular_block_bootstrap_indices,
    markowitz_weights,
)
from model import PortfolioTransformer
from portfolio_utils import (
    compute_turnover,
    project_capped_simplex,
    sharpe_ratio_loss,
)


class CoreModelTests(unittest.TestCase):
    def test_transformer_outputs_valid_long_only_weights(self):
        model = PortfolioTransformer(3, 4, d_model=8, n_heads=2, num_layers=1)
        weights = model(torch.randn(2, 5, 4, 3))
        self.assertEqual(tuple(weights.shape), (2, 4))
        self.assertTrue(torch.all(weights >= 0))
        self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(2), atol=1e-6))

    def test_recurrent_models_output_valid_weights(self):
        x = torch.randn(2, 5, 4, 3)
        for bidirectional in (False, True):
            model = RecurrentPortfolioModel(
                3, 4, hidden_size=8, num_layers=2, bidirectional=bidirectional
            )
            weights = model(x)
            self.assertEqual(tuple(weights.shape), (2, 4))
            self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(2), atol=1e-6))

    def test_weight_cap_is_respected_by_all_neural_models(self):
        x = torch.randn(3, 5, 5, 3)
        transformer = PortfolioTransformer(
            3, 5, d_model=8, n_heads=2, num_layers=1, max_weight=0.2
        )
        models = [
            transformer,
            RecurrentPortfolioModel(3, 5, hidden_size=8, max_weight=0.2),
            RecurrentPortfolioModel(
                3, 5, hidden_size=8, bidirectional=True, max_weight=0.2
            ),
        ]
        for model in models:
            weights = model(x)
            self.assertTrue((weights <= 0.2 + 1e-6).all())
            self.assertTrue(torch.allclose(weights.sum(-1), torch.ones(3), atol=1e-6))

    def test_capped_simplex_projection_is_feasible(self):
        weights = torch.tensor([[0.8, 0.1, 0.05, 0.05]])
        projected = project_capped_simplex(weights, max_weight=0.3)
        self.assertTrue((projected >= 0.0).all())
        self.assertTrue((projected <= 0.3 + 1e-6).all())
        self.assertTrue(torch.allclose(projected.sum(-1), torch.ones(1), atol=1e-6))

    def test_turnover_and_loss_are_finite(self):
        weights = torch.tensor([[0.5, 0.5], [0.6, 0.4]])
        returns = torch.tensor([[0.01, 0.02], [-0.01, 0.01]])
        risk_free = torch.zeros(2)
        expected_second = (
            0.5
            * torch.abs(
                weights[1]
                - weights[0]
                * (1.0 + returns[0])
                / torch.sum(weights[0] * (1.0 + returns[0]))
            ).sum()
        )
        self.assertTrue(
            torch.allclose(
                compute_turnover(weights, returns),
                torch.stack([torch.tensor(0.0), expected_second]),
            )
        )
        loss, diagnostics = sharpe_ratio_loss(returns, weights, risk_free)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(value) for value in diagnostics.values()))

    def test_buy_and_hold_weights_are_pre_return_weights(self):
        returns = np.array([[0.10, 0.0], [0.0, 0.10]])
        weights = buy_and_hold_weights(returns)
        np.testing.assert_allclose(weights[0], [0.5, 0.5])
        np.testing.assert_allclose(weights[1], [1.1 / 2.1, 1.0 / 2.1])

    def test_block_bootstrap_indices_are_valid(self):
        indices = circular_block_bootstrap_indices(7, n_samples=10, block_length=3)
        self.assertEqual(indices.shape, (10, 7))
        self.assertTrue(((indices >= 0) & (indices < 7)).all())

    def test_markowitz_weights_are_long_only_and_fully_invested(self):
        train_returns = np.array(
            [[0.01, 0.00, -0.01], [0.02, 0.01, 0.00], [0.00, 0.01, 0.02]]
        )
        train_rf = np.array([0.001, 0.001, 0.001])
        weights = markowitz_weights(train_returns, train_rf, n_periods=5)
        self.assertEqual(weights.shape, (5, 3))
        self.assertTrue((weights >= -1e-10).all())
        np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-8)
        np.testing.assert_allclose(weights, np.repeat(weights[:1], 5, axis=0))


if __name__ == "__main__":
    unittest.main()
