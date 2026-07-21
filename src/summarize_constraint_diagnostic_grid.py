"""Summarize validation-only grid. No test arrays are loaded."""

import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = [
    "projection_current",
    "straight_through",
    "straight_through_temp05",
    "soft_penalty",
    "evaluation_only",
]


def main():
    p = __import__("argparse").ArgumentParser()
    p.add_argument("--run-id", default="constraint_diagnostic_v1")
    a = p.parse_args()
    root = ROOT / "outputs" / a.run_id
    rows = []
    for method in METHODS:
        d = pd.read_csv(root / f"{method}.csv")
        best = d.iloc[d.validation_sharpe.idxmax()]
        audit = root / f"{method}_validation_audit.json"
        ck = ROOT / f"models/checkpoints/{a.run_id}/{method}.pt"
        subprocess.run(
            [
                sys.executable,
                "src/analyze_constrained_checkpoint.py",
                "--checkpoint",
                str(ck),
                "--output",
                str(audit),
                "--split",
                "val",
                "--seed",
                "42",
            ],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        x = json.loads(audit.read_text(encoding="utf8"))
        feasible = (
            x["feasibility_sum_error_max"] < 1e-5
            and x["feasibility_lower_violation_max"] == 0
            and x["feasibility_cap_violation_max"] < 1e-7
        )
        # Per-indicator labels; no single soft diagnostic declares collapse.
        ind = {
            "std_logits": "pass" if x["logit_std"] > 0.01 else "low",
            "effective_assets": "pass"
            if x["effective_assets_mean"] < 39
            else "near_equal_weight",
            "turnover": "pass" if x["turnover_mean"] > 0.005 else "near_zero",
            "temporal_l1_variation": "pass" if x["adjacent_l1_mean"] > 0.01 else "low",
            "cosine_similarity": "pass"
            if x["adjacent_cosine_mean"] < 0.999
            else "near_one",
            "perturbation_sensitivity": "pass"
            if x["perturbation_l1_mean"] > 1e-4
            else "low",
            "gradient_norm": "pass"
            if np.isfinite(x["output_layer_gradient_norm"])
            and x["output_layer_gradient_norm"] > 1e-10
            else "zero_or_nonfinite",
            "feasibility": "pass" if feasible else "failed",
        }
        hard = not feasible or ind["gradient_norm"] == "zero_or_nonfinite"
        core_fails = sum(
            ind[k] != "pass"
            for k in [
                "std_logits",
                "effective_assets",
                "cosine_similarity",
                "perturbation_sensitivity",
            ]
        )
        other_fails = sum(
            ind[k] != "pass" for k in ["turnover", "temporal_l1_variation"]
        )
        if hard:
            status = "infeasible"
        elif core_fails >= 3:
            status = "clearly collapsed"
        elif core_fails >= 1 or other_fails >= 1:
            status = "borderline"
        else:
            status = "non-collapsed"
        rows.append(
            {
                "method": method,
                "best_epoch": int(best.epoch),
                "best_validation_sharpe": best.validation_sharpe,
                "train_logit_std_at_best": best.logit_std,
                "train_effective_assets_at_best": best.effective_assets,
                "train_hhi_at_best": best.hhi,
                "train_maximum_weight_at_best": best.max_weight,
                "train_turnover_at_best": best.turnover,
                "train_binding_pct_at_best": best.binding_pct,
                "output_gradient_norm_at_best": best.output_grad_norm,
                "validation_logit_std": x["logit_std"],
                "validation_effective_assets": x["effective_assets_mean"],
                "validation_hhi": x["hhi_mean"],
                "validation_maximum_weight": x["maximum_weight"],
                "validation_turnover": x["turnover_mean"],
                "validation_binding_pct": x["binding_period_pct"],
                "input_perturbation_l1": x["perturbation_l1_mean"],
                "forward_feasible": feasible,
                "collapse_status": status,
                **{f"{k}_status": v for k, v in ind.items()},
                "validation_sharpe_last5_mean": d.tail(5).validation_sharpe.mean(),
                "validation_sharpe_last5_std": d.tail(5).validation_sharpe.std(),
                "stop_reason": "diagnostic budget reached (25 epochs; patience deliberately > budget)",
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(
        root / "diagnostic_grid_comparison.csv", index=False, encoding="utf-8-sig"
    )
    # Candidate selection only validation diagnostics; no test is referenced.
    candidates = out[
        (out.collapse_status != "clearly collapsed")
        & (out.collapse_status != "infeasible")
        & out.forward_feasible
        & (out.perturbation_sensitivity_status == "pass")
    ]
    if len(candidates):
        selected = candidates.sort_values(
            ["best_validation_sharpe", "validation_sharpe_last5_std"],
            ascending=[False, True],
        ).iloc[0]
        decision = {
            "selected_method": selected.method,
            "reason": "highest validation Sharpe among non-collapsed and feasible methods; tail stability breaks ties",
            "test_used_for_selection": False,
        }
    else:
        decision = {
            "selected_method": None,
            "reason": "no method met all pre-registered non-collapse and feasibility criteria",
            "test_used_for_selection": False,
        }
    (root / "validation_selection.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
