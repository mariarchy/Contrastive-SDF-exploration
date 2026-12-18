"""Repository-owned evaluation inputs."""

import os
from pathlib import Path

REPO_ROOT = Path(
    os.environ.get("SDF_REPO_ROOT", Path(__file__).resolve().parents[3])
).resolve()
BELIEF_DATA_DIR = REPO_ROOT / "data/evals/belief_recall"
