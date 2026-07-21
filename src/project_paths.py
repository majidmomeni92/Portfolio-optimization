from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
OUTPUT_METRICS_DIR = PROJECT_ROOT / "outputs" / "metrics"
OUTPUT_EXPLANATIONS_DIR = PROJECT_ROOT / "outputs" / "explanations"
LOG_DIR = PROJECT_ROOT / "logs"


def checkpoint_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    if len(path.parts) == 1:
        return CHECKPOINT_DIR / path
    return PROJECT_ROOT / path
