from pathlib import Path
from typing import Final


_ROOT_DIR: Final[Path] = Path(__file__).parent.parent
DATA_DIR: Final[Path] = _ROOT_DIR / "data"
LOGS_DIR: Final[Path] = _ROOT_DIR / "logs"
TRAINING_CONFIG_FILE: Final[Path] = _ROOT_DIR / "training-config.yml"

TORCH_GEOMETRIC_MODELS_MODULE: Final = "torch_geometric.nn.models"

TQDM_OPTIONS: Final = {
    # progress bar width
    "ncols": 156,
}
