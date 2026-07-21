"""Autograd and numerical-gradient audit of the capped-simplex projection."""

import json
from pathlib import Path
import numpy as np
import torch
from portfolio_utils import project_capped_simplex

OUT = Path(__file__).resolve().parents[1] / "outputs/constrained_diagnostics"


def grad_for(x, cap=0.2):
    x = x.clone().double().requires_grad_(True)
    y = project_capped_simplex(x, cap)
    # non-symmetric functional to expose each coordinate derivative
    loss = (y * torch.linspace(0.1, 1.0, x.numel(), dtype=torch.double)).sum()
    loss.backward()
    return y.detach().numpy(), x.grad.detach().numpy()


def finite_difference(x, cap=0.2, eps=1e-6):
    a = torch.linspace(0.1, 1.0, x.numel(), dtype=torch.double)

    def projected_score(values):
        projected = project_capped_simplex(values.unsqueeze(0), cap).squeeze(0)
        return (projected * a).sum().item()

    result = []
    for i in range(x.numel()):
        plus = x.clone()
        minus = x.clone()
        plus[i] += eps
        minus[i] -= eps
        result.append((projected_score(plus) - projected_score(minus)) / (2 * eps))
    return np.array(result)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    # Interior simplex case is precisely the Cap20 initialization regime.
    for name, x in [
        ("interior_uniform", torch.full((40,), 0.025)),
        ("binding", torch.tensor([0.7, 0.1, 0.08, 0.06, 0.03, 0.03])),
        ("boundary_near", torch.tensor([0.2, 0.2, 0.2, 0.2, 0.2, 0.0])),
    ]:
        y, g = grad_for(x)
        ng = finite_difference(x)
        rows.append(
            {
                "case": name,
                "forward_sum": float(y.sum()),
                "forward_max": float(y.max()),
                "autograd_norm": float(np.linalg.norm(g)),
                "numeric_norm": float(np.linalg.norm(ng)),
                "max_abs_gradient_error": float(np.max(np.abs(g - ng))),
                "zero_autograd_fraction": float(np.mean(np.isclose(g, 0, atol=1e-10))),
            }
        )
    # gradcheck uses an interior non-boundary point; it diagnoses local derivative.
    z = torch.full((1, 40), 0.025, dtype=torch.double, requires_grad=True)
    gradcheck = bool(
        torch.autograd.gradcheck(
            lambda q: project_capped_simplex(q, 0.2),
            (z,),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
            raise_exception=False,
        )
    )
    (OUT / "projection_gradient_audit.json").write_text(
        json.dumps({"rows": rows, "gradcheck_interior_uniform": gradcheck}, indent=2),
        encoding="utf8",
    )
    print(json.dumps({"rows": rows, "gradcheck_interior_uniform": gradcheck}, indent=2))


if __name__ == "__main__":
    main()
