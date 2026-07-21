"""Test-only feasibility, diversity and input-sensitivity audit for a checkpoint."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_checkpoint, compute_turnover
from project_paths import PROCESSED_DATA_DIR


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    x = np.nan_to_num(np.load(PROCESSED_DATA_DIR / f"X_{a.split}.npy"))
    r = np.nan_to_num(np.load(PROCESSED_DATA_DIR / f"R_{a.split}.npy"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, _ = load_checkpoint(a.checkpoint, dev)
    logits = []
    raw = []
    weights = []
    with torch.inference_mode():
        for s in range(0, len(x), 32):
            w, info = m(
                torch.from_numpy(x[s : s + 32]).float().to(dev), return_attention=True
            )
            weights.append(w.cpu().numpy())
            logits.append(info["logits"].cpu().numpy())
            raw.append(info["raw_weights"].cpu().numpy())
    w = np.concatenate(weights)
    logit_values = np.concatenate(logits)
    raw = np.concatenate(raw)
    hhi = (w * w).sum(1)
    # pairwise adjacent variation (time ordered) and random all-pair sample.
    l1 = np.abs(np.diff(w, axis=0)).sum(1)
    cos = (w[1:] * w[:-1]).sum(1) / (
        np.linalg.norm(w[1:], axis=1) * np.linalg.norm(w[:-1], axis=1)
    )
    rng = np.random.default_rng(a.seed)
    ix = rng.integers(0, len(w), 500)
    iy = rng.integers(0, len(w), 500)
    pair_l1 = np.abs(w[ix] - w[iy]).sum(1)
    pair_cos = (w[ix] * w[iy]).sum(1) / (
        np.linalg.norm(w[ix], axis=1) * np.linalg.norm(w[iy], axis=1)
    )
    # Small standardized perturbation, intentionally test-only diagnostic after selection.
    scale = np.std(x, axis=(0, 1, 2), keepdims=True)
    xp = x.copy()
    xp[: min(32, len(x))] += 0.01 * scale
    with torch.inference_mode():
        wp = m(torch.from_numpy(xp[: min(32, len(x))]).float().to(dev)).cpu().numpy()
    pert = np.abs(wp - w[: len(wp)]).sum(1)
    # output-head gradient on one deterministic batch
    m.zero_grad()
    ww, info = m(torch.from_numpy(x[:32]).float().to(dev), return_attention=True)
    loss = (ww * torch.linspace(0.1, 1, ww.shape[1], device=dev)).sum()
    loss.backward()
    gn = float(m.score.weight.grad.norm().cpu())
    out = {
        "split": a.split,
        "n_periods": int(len(w)),
        "logit_mean": float(logit_values.mean()),
        "logit_std": float(logit_values.std()),
        "weight_std": float(w.std()),
        "maximum_weight": float(w.max()),
        "minimum_weight": float(w.min()),
        "hhi_mean": float(hhi.mean()),
        "effective_assets_mean": float((1 / hhi).mean()),
        "turnover_mean": float(
            compute_turnover(torch.from_numpy(w), torch.from_numpy(r)).mean()
        ),
        "binding_period_pct": float(100 * (raw.max(1) > m.max_weight + 1e-8).mean()),
        "assets_at_cap_mean": float((w >= m.max_weight - 1e-8).sum(1).mean()),
        "feasibility_sum_error_max": float(np.abs(w.sum(1) - 1).max()),
        "feasibility_lower_violation_max": float(max(0, -w.min())),
        "feasibility_cap_violation_max": float(max(0, w.max() - m.max_weight)),
        "adjacent_l1_mean": float(l1.mean()),
        "random_pair_l1_mean": float(pair_l1.mean()),
        "adjacent_cosine_mean": float(cos.mean()),
        "random_pair_cosine_mean": float(pair_cos.mean()),
        "perturbation_l1_mean": float(pert.mean()),
        "output_layer_gradient_norm": gn,
    }
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
