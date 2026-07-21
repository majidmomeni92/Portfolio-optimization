import argparse
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from baseline_models import create_recurrent_model
from portfolio_utils import (
    compute_portfolio_returns,
    compute_turnover,
    sharpe_ratio_loss,
    validate_max_weight,
)
from project_paths import PROCESSED_DATA_DIR, checkpoint_path
from reproducibility import set_global_seed


def load_split(split):
    return (
        np.load(PROCESSED_DATA_DIR / f"X_{split}.npy"),
        np.load(PROCESSED_DATA_DIR / f"R_{split}.npy"),
        np.load(PROCESSED_DATA_DIR / f"RF_{split}.npy"),
    )


def make_loader(split, batch_size):
    x, r, rf = load_split(split)
    dataset = TensorDataset(
        torch.from_numpy(x).float(),
        torch.from_numpy(r).float(),
        torch.from_numpy(rf).float(),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def validation_sharpe(model, loader, device, transaction_cost):
    weights, returns, risk_free = [], [], []
    model.eval()
    with torch.inference_mode():
        for x_batch, r_batch, rf_batch in loader:
            weights.append(model(x_batch.to(device)).cpu())
            returns.append(r_batch)
            risk_free.append(rf_batch)
    weights = torch.cat(weights)
    returns = torch.cat(returns)
    risk_free = torch.cat(risk_free)
    net = compute_portfolio_returns(weights, returns)
    net = net - transaction_cost * compute_turnover(weights)
    return ((net - risk_free).mean() / net.std(unbiased=False).clamp_min(1e-6)).item()


def train_kind(kind, args, device):
    train_loader = make_loader("train", args.batch_size)
    val_loader = make_loader("val", args.batch_size)
    x_train, r_train, _ = load_split("train")
    model = create_recurrent_model(
        kind, x_train.shape[-1], r_train.shape[-1], max_weight=args.max_weight
    ).to(device)
    optimizer = Adam(model.parameters(), lr=args.learning_rate)
    best_sharpe = -np.inf
    stale = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        previous_weights = None
        losses = []
        for x_batch, r_batch, rf_batch in train_loader:
            x_batch = x_batch.to(device)
            r_batch = r_batch.to(device)
            rf_batch = rf_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            weights = model(x_batch)
            loss, _ = sharpe_ratio_loss(
                r_batch,
                weights,
                rf_batch,
                previous_weights=previous_weights,
                entropy_coefficient=args.entropy_coefficient,
                transaction_cost=args.transaction_cost,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            previous_weights = weights[-1].detach()
            losses.append(loss.item())

        score = validation_sharpe(model, val_loader, device, args.transaction_cost)
        print(
            f"{kind.upper()} epoch {epoch:03d} | "
            f"loss={np.mean(losses):.4f} | val weekly Sharpe={score:.4f}"
        )
        if score > best_sharpe + 1e-4:
            best_sharpe = score
            stale = 0
            checkpoint = checkpoint_path(Path(args.checkpoint_dir) / f"best_{kind}.pt")
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "kind": kind,
                    "n_features": x_train.shape[-1],
                    "n_assets": r_train.shape[-1],
                    "transaction_cost": args.transaction_cost,
                    "max_weight": args.max_weight,
                },
                checkpoint,
            )
        else:
            stale += 1
            if stale >= args.patience:
                break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--transaction-cost", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--checkpoint-dir",
        default=".",
        help="Directory for best_lstm.pt and best_bilstm.pt, relative to the project root.",
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--max-weight",
        type=float,
        default=1.0,
        help="Maximum long-only portfolio weight per asset; 1.0 disables the cap.",
    )
    args = parser.parse_args()

    set_global_seed(args.seed, deterministic=args.deterministic)
    _, r_train, _ = load_split("train")
    validate_max_weight(args.max_weight, r_train.shape[-1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for kind in ["lstm", "bilstm"]:
        train_kind(kind, args, device)


if __name__ == "__main__":
    main()
