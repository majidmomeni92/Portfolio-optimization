import argparse
import hashlib
import json
import platform
import sys

import numpy as np
import torch
from torch.optim import AdamW

from data_module import create_train_val_dataloaders
from model import MODEL_CONFIG, PortfolioTransformer
from portfolio_utils import (
    compute_portfolio_returns,
    compute_turnover,
    sharpe_ratio_loss,
    validate_max_weight,
)
from project_paths import PROCESSED_DATA_DIR, checkpoint_path
from reproducibility import set_global_seed


def load_arrays():
    arrays = {}
    for split in ["train", "val"]:
        arrays[f"X_{split}"] = np.nan_to_num(
            np.load(PROCESSED_DATA_DIR / f"X_{split}.npy")
        )
        arrays[f"R_{split}"] = np.nan_to_num(
            np.load(PROCESSED_DATA_DIR / f"R_{split}.npy")
        )
        arrays[f"RF_{split}"] = np.nan_to_num(
            np.load(PROCESSED_DATA_DIR / f"RF_{split}.npy")
        )
    return arrays


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_sharpe(model, loader, device, transaction_cost):
    all_weights, all_returns, all_rf = [], [], []
    model.eval()
    with torch.inference_mode():
        for x_batch, r_batch, rf_batch in loader:
            all_weights.append(model(x_batch.to(device)).cpu())
            all_returns.append(r_batch)
            all_rf.append(rf_batch)

    weights = torch.cat(all_weights)
    asset_returns = torch.cat(all_returns)
    risk_free = torch.cat(all_rf)
    gross_returns = compute_portfolio_returns(weights, asset_returns)
    turnover = compute_turnover(weights, asset_returns)
    net_returns = gross_returns - transaction_cost * turnover
    excess = net_returns - risk_free
    return (excess.mean() / excess.std(unbiased=False).clamp_min(1e-6)).item()


def save_checkpoint(
    model, path, data, args, best_val_sharpe, epoch, global_step, device
):
    metadata = json.loads(
        (PROCESSED_DATA_DIR / "metadata.json").read_text(encoding="utf-8")
    )
    path = checkpoint_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": {
                **MODEL_CONFIG,
                "max_weight": args.max_weight,
                "temperature": args.temperature,
                "constraint_method": args.constraint_method,
            },
            "n_features": data["X_train"].shape[-1],
            "n_assets": data["R_train"].shape[-1],
            "transaction_cost": args.transaction_cost,
            "entropy_coefficient": args.entropy_coefficient,
            "weight_decay": args.weight_decay,
            "turnover_definition": "drift_adjusted_one_way; initial formation excluded",
            "training_objective_scope": (
                "full_train_split"
                if args.batch_size <= 0
                else "chronological_minibatch"
            ),
            "seed": args.seed,
            "training_args": vars(args),
            "best_epoch": epoch,
            "global_step_at_checkpoint": global_step,
            "runtime": {
                "python": sys.version,
                "platform": platform.platform(),
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "device": str(device),
            },
            "processed_data_sha256": {
                path.name: sha256_file(path)
                for path in sorted(PROCESSED_DATA_DIR.glob("*"))
                if path.is_file()
            },
            "best_validation_holding_period_sharpe": best_val_sharpe,
            "best_validation_weekly_sharpe": best_val_sharpe,
            "data_metadata": metadata,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="0 uses the complete train split for the non-decomposable Sharpe loss.",
    )
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--entropy-coefficient", type=float, default=0.001)
    parser.add_argument("--transaction-cost", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--constraint-method",
        choices=["projection", "straight_through", "none", "soft_penalty"],
        default="projection",
    )
    parser.add_argument("--soft-cap-penalty", type=float, default=0.0)
    parser.add_argument(
        "--gradient-clip", type=float, default=1.0, help="0 disables clipping"
    )
    parser.add_argument("--diagnostics-csv", default=None)
    parser.add_argument("--checkpoint-path", default="best_model.pt")
    parser.add_argument(
        "--max-weight",
        type=float,
        default=1.0,
        help="Maximum long-only portfolio weight per asset; 1.0 disables the cap.",
    )
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "auto"],
        default="cpu",
        help="CPU is the reproducible default; 'auto' restores hardware selection.",
    )
    args = parser.parse_args()

    if args.diagnostics_csv:
        diagnostics_path = checkpoint_path(args.diagnostics_csv)
        if diagnostics_path.exists():
            raise FileExistsError(
                f"Refusing to append to existing diagnostics file: {diagnostics_path}"
            )

    set_global_seed(args.seed, deterministic=args.deterministic)

    data = load_arrays()
    validate_max_weight(args.max_weight, data["R_train"].shape[-1])
    train_loader, val_loader = create_train_val_dataloaders(
        data["X_train"],
        data["R_train"],
        data["RF_train"],
        data["X_val"],
        data["R_val"],
        data["RF_val"],
        batch_size=args.batch_size,
    )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        device = torch.device(args.device)
    model = PortfolioTransformer(
        n_features=data["X_train"].shape[-1],
        n_assets=data["R_train"].shape[-1],
        **MODEL_CONFIG,
        max_weight=args.max_weight,
        temperature=args.temperature,
        constraint_method=args.constraint_method,
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    def lr_factor(step):
        step = max(step + 1, 1)
        if step <= args.warmup_steps:
            return step / args.warmup_steps
        return (args.warmup_steps / step) ** 0.5

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    best_val_sharpe = -np.inf
    stale_epochs = 0
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, sharpes, turnovers, diags = [], [], [], []
        previous_weights = None
        previous_asset_returns = None

        for x_batch, r_batch, rf_batch in train_loader:
            x_batch = x_batch.to(device)
            r_batch = r_batch.to(device)
            rf_batch = rf_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            weights, info = model(x_batch, return_info=True)
            loss, diagnostics = sharpe_ratio_loss(
                r_batch,
                weights,
                rf_batch,
                previous_weights=previous_weights,
                previous_asset_returns=previous_asset_returns,
                entropy_coefficient=args.entropy_coefficient,
                transaction_cost=args.transaction_cost,
            )
            if (
                args.constraint_method in {"soft_penalty", "none"}
                and args.soft_cap_penalty
            ):
                loss = (
                    loss
                    + args.soft_cap_penalty
                    * torch.relu(info["raw_weights"] - args.max_weight).square().mean()
                )
            loss.backward()
            output_grad = (
                model.score.weight.grad.norm().item()
                if model.score.weight.grad is not None
                else float("nan")
            )
            if args.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=args.gradient_clip
                )
            optimizer.step()
            scheduler.step()
            global_step += 1

            previous_weights = weights[-1].detach()
            previous_asset_returns = r_batch[-1].detach()
            losses.append(loss.item())
            sharpes.append(diagnostics["sharpe"].item())
            turnovers.append(diagnostics["turnover"].item())
            with torch.no_grad():
                hhi = weights.square().sum(-1)
                diags.append(
                    {
                        "loss": loss.item(),
                        "logit_mean": info["logits"].mean().item(),
                        "logit_std": info["logits"].std().item(),
                        "weight_mean": weights.mean().item(),
                        "weight_std": weights.std().item(),
                        "entropy": (
                            -(weights.clamp_min(1e-8) * weights.clamp_min(1e-8).log())
                            .sum(-1)
                            .mean()
                        ).item(),
                        "max_weight": weights.max().item(),
                        "hhi": hhi.mean().item(),
                        "effective_assets": (1 / hhi).mean().item(),
                        "output_grad_norm": output_grad,
                        "binding_pct": (
                            info["raw_weights"].max(-1).values > args.max_weight + 1e-8
                        )
                        .float()
                        .mean()
                        .item(),
                        "assets_at_cap": (weights >= args.max_weight - 1e-8)
                        .float()
                        .sum(-1)
                        .mean()
                        .item(),
                    }
                )

        val_sharpe = evaluate_sharpe(model, val_loader, device, args.transaction_cost)
        print(
            f"Epoch {epoch:03d} | Loss={np.mean(losses):.4f} | "
            f"Train holding-period Sharpe={np.mean(sharpes):.4f} | "
            f"Val holding-period Sharpe={val_sharpe:.4f} | "
            f"Turnover={np.mean(turnovers):.4f} | "
            f"LR={optimizer.param_groups[0]['lr']:.2e}"
        )
        if args.diagnostics_csv:
            import csv

            path = checkpoint_path(args.diagnostics_csv)
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "train_sharpe": float(np.mean(sharpes)),
                "validation_sharpe": val_sharpe,
                "turnover": float(np.mean(turnovers)),
                "lr": optimizer.param_groups[0]["lr"],
            }
            for key in diags[0]:
                row[key] = float(np.mean([d[key] for d in diags]))
            exists = path.exists()
            with path.open("a", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=row.keys())
                if not exists:
                    w.writeheader()
                w.writerow(row)

        if val_sharpe > best_val_sharpe + 1e-4:
            best_val_sharpe = val_sharpe
            stale_epochs = 0
            save_checkpoint(
                model,
                args.checkpoint_path,
                data,
                args,
                best_val_sharpe,
                epoch,
                global_step,
                device,
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print("Early stopping triggered.")
                break

    print(f"Best validation holding-period Sharpe: {best_val_sharpe:.4f}")


if __name__ == "__main__":
    main()
