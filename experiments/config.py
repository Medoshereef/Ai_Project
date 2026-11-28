"""Central experiment settings so everyone runs the same thing."""
from pathlib import Path

TASK_SIZES = [20, 50, 100, 200]
SEEDS = list(range(10))
ALPHAS = [0.0, 0.5, 1.0]
RESULTS_DIR = str(Path(__file__).resolve().parent.parent / "results")
