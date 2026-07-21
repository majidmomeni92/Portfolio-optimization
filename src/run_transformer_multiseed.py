"""Final fixed-configuration Transformer experiment; test is called after training only."""

import argparse
import subprocess
import sys
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run(cmd, log):
    r = subprocess.run(
        cmd, cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    log.write_text(r.stdout, encoding="utf8")
    r.check_returncode()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--entropy-coefficient", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--gradient-clip", type=float, default=1.0)
    a = p.parse_args()
    root = ROOT / "outputs" / "runs" / a.run_id
    root.mkdir(parents=True, exist_ok=True)
    all = []
    for seed in a.seeds:
        for scenario, cap, method in [
            ("base", "1.0", "projection"),
            ("cap20", ".2", "straight_through"),
        ]:
            d = root / f"{scenario}_seed_{seed}"
            d.mkdir(exist_ok=True)
            ck = f"models/checkpoints/{a.run_id}/{scenario}_seed_{seed}/transformer.pt"
            temp = 1.0 if scenario == "base" else a.temperature
            train = [
                sys.executable,
                "src/train.py",
                "--epochs",
                str(a.epochs),
                "--patience",
                str(a.patience),
                "--seed",
                str(seed),
                "--deterministic",
                "--max-weight",
                cap,
                "--constraint-method",
                method,
                "--temperature",
                str(temp),
                "--learning-rate",
                str(a.learning_rate),
                "--entropy-coefficient",
                str(a.entropy_coefficient),
                "--weight-decay",
                str(a.weight_decay),
                "--gradient-clip",
                str(a.gradient_clip),
                "--checkpoint-path",
                ck,
                "--diagnostics-csv",
                str(d / "train_diagnostics.csv"),
            ]
            run(train, d / "train.log")
            # Test is used only after the fixed configuration/checkpoint is set by validation.
            ev = [
                sys.executable,
                "src/evaluate.py",
                "--checkpoint-path",
                ck,
                "--output-dir",
                str(d / "metrics"),
                "--bootstrap-samples",
                "5000",
                "--bootstrap-block-length",
                "4",
                "--bootstrap-seed",
                str(seed),
                "--max-weight",
                cap,
            ]
            run(ev, d / "evaluate.log")
            run(
                [
                    sys.executable,
                    "src/analyze_constrained_checkpoint.py",
                    "--checkpoint",
                    ck,
                    "--output",
                    str(d / "test_audit.json"),
                    "--split",
                    "test",
                    "--seed",
                    str(seed),
                ],
                d / "audit.log",
            )
            m = pd.read_csv(d / "metrics/evaluation_metrics.csv")
            r = m[m.strategy == "Transformer"].iloc[0].to_dict()
            r.update(
                {
                    "seed": seed,
                    "scenario": scenario,
                    **json.loads((d / "test_audit.json").read_text(encoding="utf8")),
                }
            )
            all.append(r)
    df = pd.DataFrame(all)
    df.to_csv(root / "transformer_seed_results.csv", index=False, encoding="utf-8-sig")
    nums = df.select_dtypes("number").columns
    df.groupby("scenario")[nums].agg(["mean", "std", "median", "min", "max"]).to_csv(
        root / "transformer_multiseed_summary.csv", encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
