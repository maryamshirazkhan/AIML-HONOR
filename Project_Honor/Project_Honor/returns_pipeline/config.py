"""Central configuration shared by every part of the pipeline."""
from pathlib import Path

SEED = 23
ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

N_ORDERS = 1000
N_RETURNS = 300
N_CUSTOMERS = 200
N_MONTHS = 12

CATEGORIES = ["dress", "shoes", "shirt", "jacket"]
REASONS = ["size", "defect", "changed_mind"]
GRADES = ["A", "B", "C"]
GRADE_PROBS = [0.5, 0.3, 0.2]


def ensure_output_dir(path: Path = OUTPUT_DIR) -> Path:
    """Create (if needed) and return the directory for generated artefacts."""
    path.mkdir(parents=True, exist_ok=True)
    return path
