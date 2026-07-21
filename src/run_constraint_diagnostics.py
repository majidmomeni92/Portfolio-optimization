"""Validation-only short diagnostic grid; intentionally never calls evaluate.py."""

import argparse
import subprocess
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = [
    (
        "projection_current",
        {
            "constraint-method": "projection",
            "learning-rate": "0.0001",
            "temperature": "1.0",
            "entropy-coefficient": "0.001",
            "weight-decay": "0.0001",
            "gradient-clip": "1.0",
            "soft-cap-penalty": "0",
        },
    ),
    (
        "straight_through",
        {
            "constraint-method": "straight_through",
            "learning-rate": "0.0001",
            "temperature": "1.0",
            "entropy-coefficient": "0.001",
            "weight-decay": "0.0001",
            "gradient-clip": "1.0",
            "soft-cap-penalty": "0",
        },
    ),
    (
        "straight_through_temp05",
        {
            "constraint-method": "straight_through",
            "learning-rate": "0.0001",
            "temperature": "0.5",
            "entropy-coefficient": "0.001",
            "weight-decay": "0.0001",
            "gradient-clip": "1.0",
            "soft-cap-penalty": "0",
        },
    ),
    (
        "soft_penalty",
        {
            "constraint-method": "soft_penalty",
            "learning-rate": "0.0001",
            "temperature": "1.0",
            "entropy-coefficient": "0.001",
            "weight-decay": "0.0001",
            "gradient-clip": "1.0",
            "soft-cap-penalty": "10",
        },
    ),
    (
        "evaluation_only",
        {
            "constraint-method": "none",
            "learning-rate": "0.0001",
            "temperature": "1.0",
            "entropy-coefficient": "0.001",
            "weight-decay": "0.0001",
            "gradient-clip": "1.0",
            "soft-cap-penalty": "0",
        },
    ),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="constraint_diagnostic_v1")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    out = ROOT / "outputs" / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, cfg in CONFIGS:
        csv = out / f"{name}.csv"
        ck = f"models/checkpoints/{a.run_id}/{name}.pt"
        cmd = [
            sys.executable,
            "src/train.py",
            "--epochs",
            str(a.epochs),
            "--patience",
            str(a.epochs + 1),
            "--seed",
            str(a.seed),
            "--deterministic",
            "--max-weight",
            ".2",
            "--checkpoint-path",
            ck,
            "--diagnostics-csv",
            str(csv),
        ]
        for k, v in cfg.items():
            cmd.extend(["--" + k, v])
        log = out / f"{name}.log"
        done = subprocess.run(
            cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        log.write_text(done.stdout, encoding="utf8")
        if done.returncode:
            raise RuntimeError(name)
        d = pd.read_csv(csv)
        last = d.iloc[-1]
        tail = d.tail(min(5, len(d)))
        rows.append(
            {
                "method": name,
                **cfg,
                "epochs": len(d),
                "last_validation_sharpe": last.validation_sharpe,
                "last_logit_std": last.logit_std,
                "last_effective_assets": last.effective_assets,
                "last_turnover": last.turnover,
                "last_binding_pct": last.binding_pct,
                "last_output_grad_norm": last.output_grad_norm,
                "validation_sharpe_tail_std": tail.validation_sharpe.std(),
            }
        )
    pd.DataFrame(rows).to_csv(
        out / "validation_only_method_comparison.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
