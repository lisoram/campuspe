"""Central configuration: paths, constants and seeding."""
import random
from pathlib import Path

import numpy as np

SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
SKILLS = ROOT / "skills"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LABELS = ["No Fit", "Potential Fit", "Good Fit"]


def set_seed(seed: int = SEED) -> None:
    """Seed random, numpy and (if importable) torch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
