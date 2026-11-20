"""Central experiment settings so everyone runs the same thing."""
TASK_SIZES = [20, 50, 100, 200]
SEEDS = [0, 1, 2, 3, 4]          # repeat each experiment for mean/std
ALPHAS = [0.0, 0.5, 1.0]         # cost-only, balanced, time-only
RESULTS_DIR = "results"
