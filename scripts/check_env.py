"""Verify the environment: print library versions and test the embedding model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import importlib

from src.config import EMBEDDING_MODEL, set_seed

set_seed()

for name in ["pandas", "numpy", "sklearn", "lightgbm", "sentence_transformers",
             "datasets", "pypdf", "streamlit", "matplotlib", "seaborn", "jupyter_core"]:
    mod = importlib.import_module(name)
    print(f"{name}: {getattr(mod, '__version__', 'unknown')}")

from sentence_transformers import SentenceTransformer

model = SentenceTransformer(EMBEDDING_MODEL)
emb = model.encode("Built REST APIs in Flask")
print("Embedding shape:", emb.shape)
