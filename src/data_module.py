import torch
from torch.utils.data import DataLoader, TensorDataset


def _dataset(x, r, rf):
    return TensorDataset(
        torch.from_numpy(x).float(),
        torch.from_numpy(r).float(),
        torch.from_numpy(rf).float(),
    )


def create_train_val_dataloaders(
    X_train,
    R_train,
    RF_train,
    X_val,
    R_val,
    RF_val,
    batch_size: int = 0,
    num_workers: int = 0,
):
    """Create chronological loaders without reading or accepting test data.

    ``batch_size <= 0`` uses the complete training split in one batch.  This is
    the scientifically appropriate default for the non-decomposable Sharpe
    objective used by this project.
    """
    train_ds = _dataset(X_train, R_train, RF_train)
    val_ds = _dataset(X_val, R_val, RF_val)
    train_batch_size = len(train_ds) if batch_size <= 0 else batch_size
    return (
        DataLoader(
            train_ds,
            batch_size=train_batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        DataLoader(
            val_ds,
            batch_size=len(val_ds),
            shuffle=False,
            num_workers=num_workers,
        ),
    )


def create_dataloaders(
    X_train,
    R_train,
    RF_train,
    X_val,
    R_val,
    RF_val,
    X_test,
    R_test,
    RF_test,
    batch_size: int = 0,
    num_workers: int = 0,
):
    train_loader, val_loader = create_train_val_dataloaders(
        X_train,
        R_train,
        RF_train,
        X_val,
        R_val,
        RF_val,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    test_ds = _dataset(X_test, R_test, RF_test)
    test_loader = DataLoader(
        test_ds,
        batch_size=len(test_ds),
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, test_loader
