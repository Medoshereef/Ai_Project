"""Read results/*.csv and produce: convergence curves, cost/makespan bars, utilization, runtime, GA-vs-MA."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.config import RESULTS_DIR


ALG_ORDER = ["min_cost", "min_time", "GA", "MA"]


def _ordered_algs(algs):
    present = set(algs)
    ordered = [a for a in ALG_ORDER if a in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def history_on_eval_grid(history: np.ndarray, total_evals: float, initial_evals: float, grid: np.ndarray) -> np.ndarray:
    """Map one run's per-generation best-fitness history onto an evaluations axis.

    `history[0]` is the state after the initial population (`initial_evals` evaluations) and
    `history[-1]` the state when the run stopped (`total_evals`). Generations are spread
    linearly in between, which is accurate for GA (a fixed number of evaluations per
    generation) and a close approximation for MA. Values are held flat past the end.
    """
    history = np.asarray(history, dtype=float)
    if len(history) == 1:
        return np.full(len(grid), history[0])
    x = np.linspace(initial_evals, total_evals, len(history))
    return np.interp(grid, x, history)


def plot_convergence_curves(history_df: pd.DataFrame, out_dir: Path, alpha: float = 0.5,
                            perf_df: pd.DataFrame | None = None, initial_evals: int = 40):
    """Mean best-so-far fitness (+/- 1 std over seeds) versus fitness evaluations used.

    GA and MA stop after a different number of generations for the same evaluation budget, so
    plotting by generation compares unequal amounts of work and averages fewer seeds at the tail.
    With `perf_df` (needs an `evaluations` column) every run is rescaled to evaluations; without
    it the plot falls back to the generation axis.
    """
    sub = history_df[(history_df["alpha"] == alpha) & (history_df["algorithm"].isin(["GA", "MA"]))]
    task_sizes = sorted(sub["task_count"].unique())
    if not task_sizes:
        return None

    use_evals = perf_df is not None and "evaluations" in perf_df.columns
    totals = {}
    if use_evals:
        totals = perf_df.set_index(["task_count", "alpha", "seed", "algorithm"])["evaluations"].to_dict()

    ncols = min(2, len(task_sizes))
    nrows = (len(task_sizes) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), squeeze=False)

    for ax, tc in zip(axes.flat, task_sizes):
        df_tc = sub[sub["task_count"] == tc]
        for alg, color in (("GA", "#1f77b4"), ("MA", "#d62728")):
            runs = df_tc[df_tc["algorithm"] == alg]
            if runs.empty:
                continue
            if use_evals:
                curves = []
                run_totals = []
                for seed, g in runs.groupby("seed"):
                    total = totals.get((tc, alpha, seed, alg))
                    if total is None:
                        continue
                    run_totals.append(total)
                    curves.append((g.sort_values("generation")["fitness"].to_numpy(), total))
                if not curves:
                    continue
                grid = np.linspace(initial_evals, min(run_totals), 200)   # range every seed covers
                mat = np.vstack([history_on_eval_grid(h, t, initial_evals, grid) for h, t in curves])
                x, mean, std = grid, mat.mean(axis=0), mat.std(axis=0, ddof=1) if len(mat) > 1 else np.zeros(len(grid))
            else:
                stats = runs.groupby("generation")["fitness"].agg(["mean", "std"]).reset_index()
                x, mean, std = stats["generation"], stats["mean"], stats["std"].fillna(0.0)
            ax.plot(x, mean, label=alg, color=color, linewidth=2)
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.15)
        ax.set_title(f"{tc} Tasks (alpha={alpha})")
        ax.set_xlabel("Fitness evaluations" if use_evals else "Generation")
        ax.set_ylabel("Best Fitness (lower is better)")
        ax.grid(alpha=0.3)
        ax.legend()

    for ax in axes.flat[len(task_sizes):]:
        ax.set_visible(False)

    fig.suptitle("GA vs MA Convergence Curves", fontsize=14)
    fig.tight_layout()
    out_path = out_dir / "convergence_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_algorithm_convergence(history_df: pd.DataFrame, perf_df: pd.DataFrame,
                               out_dir: Path, algorithm: str, alpha: float = 0.5,
                               initial_evals: int = 40):
    """Save a standalone per-task-size convergence figure for one optimizer."""
    if algorithm not in {"GA", "MA"}:
        raise ValueError("algorithm must be 'GA' or 'MA'.")
    sub = history_df[(history_df["alpha"] == alpha) & (history_df["algorithm"] == algorithm)]
    task_sizes = sorted(sub["task_count"].unique())
    if not task_sizes:
        return None

    totals = perf_df.set_index(["task_count", "alpha", "seed", "algorithm"])["evaluations"].to_dict()
    ncols = min(2, len(task_sizes))
    nrows = (len(task_sizes) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows), squeeze=False)

    for ax, task_count in zip(axes.flat, task_sizes):
        runs = sub[sub["task_count"] == task_count]
        curves, run_totals = [], []
        for seed, group in runs.groupby("seed"):
            total = totals.get((task_count, alpha, seed, algorithm))
            if total is None:
                continue
            run_totals.append(total)
            curves.append((group.sort_values("generation")["fitness"].to_numpy(), total))
        if curves:
            grid = np.linspace(initial_evals, min(run_totals), 200)
            matrix = np.vstack([history_on_eval_grid(h, total, initial_evals, grid) for h, total in curves])
            mean = matrix.mean(axis=0)
            std = matrix.std(axis=0, ddof=1) if len(matrix) > 1 else np.zeros(len(grid))
            ax.plot(grid, mean, label=algorithm, linewidth=2.2, color="#2369aa" if algorithm == "GA" else "#d0584c")
            ax.fill_between(grid, mean - std, mean + std, alpha=0.16, color="#2369aa" if algorithm == "GA" else "#d0584c")
        ax.set_title(f"{task_count} tasks · α={alpha}")
        ax.set_xlabel("Fitness evaluations")
        ax.set_ylabel("Best fitness (lower is better)")
        ax.grid(alpha=0.25)

    for ax in axes.flat[len(task_sizes):]:
        ax.set_visible(False)
    fig.suptitle(f"{algorithm} Convergence by Workload", fontsize=14)
    fig.tight_layout()
    out_path = out_dir / f"{algorithm.lower()}_convergence.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_parameter_effects(sweep_df: pd.DataFrame, out_dir: Path, algorithm: str):
    """Plot one-factor sweep means with across-run standard deviations."""
    sub = sweep_df[sweep_df["algorithm"] == algorithm]
    parameters = list(dict.fromkeys(sub["parameter"].tolist()))
    if not parameters:
        return None
    ncols = 2
    nrows = (len(parameters) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 3.2 * nrows), squeeze=False)
    color = "#2369aa" if algorithm == "GA" else "#d0584c"

    for ax, parameter in zip(axes.flat, parameters):
        part = sub[sub["parameter"] == parameter]
        values = list(dict.fromkeys(part["value"].tolist()))
        grouped = part.groupby("value")["fitness"].agg(["mean", "std"]).reindex(values)
        means = grouped["mean"].to_numpy()
        deviations = grouped["std"].fillna(0.0).to_numpy()
        x = np.arange(len(values))
        ax.errorbar(x, means, yerr=deviations, fmt="o-", color=color, linewidth=1.8,
                    markersize=5, capsize=3)
        ax.set_xticks(range(len(values)), values, rotation=25, ha="right")
        ax.set_title(parameter.replace("_", " ").title())
        ax.set_ylabel("Mean fitness (lower is better)")
        lower = float(np.min(means - deviations))
        upper = float(np.max(means + deviations))
        padding = max((upper - lower) * 0.18, 0.003)
        ax.set_ylim(max(0.0, lower - padding), upper + padding)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes.flat[len(parameters):]:
        ax.set_visible(False)
    fig.suptitle(f"{algorithm} Parameter Effects · α=0.5", fontsize=14)
    fig.tight_layout()
    out_path = out_dir / f"{algorithm.lower()}_parameter_effects.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_cost_makespan_bars(perf_df: pd.DataFrame, out_dir: Path, alpha: float = 0.5):
    sub = perf_df[perf_df["alpha"] == alpha]
    algs = _ordered_algs(sub["algorithm"].unique())
    task_sizes = sorted(sub["task_count"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in (
        (axes[0], "makespan", "Mean Makespan (lower is better)"),
        (axes[1], "total_cost", "Mean Total Cost (lower is better)"),
    ):
        piv = sub.groupby(["task_count", "algorithm"])[metric].mean().unstack().reindex(index=task_sizes, columns=algs)
        piv.plot(kind="bar", ax=ax, width=0.8)
        ax.set_title(f"{title} (alpha={alpha})")
        ax.set_xlabel("Task Count")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "cost_makespan_bars.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_utilization(perf_df: pd.DataFrame, out_dir: Path, alpha: float = 0.5):
    sub = perf_df[perf_df["alpha"] == alpha]
    algs = _ordered_algs(sub["algorithm"].unique())
    task_sizes = sorted(sub["task_count"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in (
        (axes[0], "cpu_utilization", "Mean CPU Utilization (%)"),
        (axes[1], "ram_utilization", "Mean RAM Utilization (%)"),
    ):
        piv = sub.groupby(["task_count", "algorithm"])[metric].mean().unstack().reindex(index=task_sizes, columns=algs)
        piv.plot(kind="bar", ax=ax, width=0.8)
        ax.set_title(f"{title} (alpha={alpha})")
        ax.set_xlabel("Task Count")
        ax.set_ylabel("Utilization (%)")
        ax.set_ylim(0, 105)
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "utilization.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_runtime(perf_df: pd.DataFrame, out_dir: Path):
    algs = _ordered_algs(perf_df["algorithm"].unique())
    task_sizes = sorted(perf_df["task_count"].unique())

    fig, ax = plt.subplots(figsize=(8, 5))
    for alg in algs:
        means = perf_df[perf_df["algorithm"] == alg].groupby("task_count")["runtime"].mean().reindex(task_sizes)
        ax.plot(task_sizes, means, marker="o", label=alg, linewidth=2)

    ax.set_title("Mean Runtime vs Task Count")
    ax.set_xlabel("Task Count")
    ax.set_ylabel("Runtime (seconds, log scale)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    out_path = out_dir / "runtime.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_ga_vs_ma(perf_df: pd.DataFrame, out_dir: Path):
    modes = (
        sorted(perf_df["budget_mode"].unique())
        if "budget_mode" in perf_df.columns
        else ["default"]
    )
    sub_all = perf_df[perf_df["algorithm"].isin(["GA", "MA"])]
    alphas = sorted(sub_all["alpha"].unique())
    task_sizes = sorted(sub_all["task_count"].unique())

    fig, axes = plt.subplots(
        len(modes), len(alphas),
        figsize=(5 * len(alphas), 4.2 * len(modes)),
        squeeze=False,
    )
    for r_idx, mode in enumerate(modes):
        sub_mode = sub_all if mode == "default" else sub_all[sub_all["budget_mode"] == mode]
        for c_idx, alpha in enumerate(alphas):
            ax = axes[r_idx][c_idx]
            piv = (
                sub_mode[sub_mode["alpha"] == alpha]
                .groupby(["task_count", "algorithm"])["fitness"]
                .mean()
                .unstack()
                .reindex(index=task_sizes, columns=["GA", "MA"])
            )
            piv.plot(kind="bar", ax=ax, color=["#1f77b4", "#d62728"], width=0.7)
            ax.set_title(f"{mode}: GA vs MA (alpha={alpha})")
            ax.set_xlabel("Task Count")
            ax.set_ylabel("Fitness (lower is better)")
            ax.tick_params(axis="x", rotation=0)
            ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path = out_dir / "ga_vs_ma.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_all_plots(results_dir=RESULTS_DIR) -> list[Path]:
    results_dir = Path(results_dir)
    perf_file = results_dir / "performance_results.csv"
    hist_file = results_dir / "convergence_history.csv"
    if not perf_file.exists() or not hist_file.exists():
        raise FileNotFoundError("Missing performance_results.csv or convergence_history.csv. Run experiments first.")

    perf_df = pd.read_csv(perf_file)
    hist_df = pd.read_csv(hist_file)

    perf_eq = perf_df[perf_df["budget_mode"] == "equal_evaluations"] if "budget_mode" in perf_df.columns else perf_df
    hist_eq = hist_df[hist_df["budget_mode"] == "equal_evaluations"] if "budget_mode" in hist_df.columns else hist_df

    out_dir = results_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [
        plot_convergence_curves(hist_eq, out_dir, perf_df=perf_eq),
        plot_algorithm_convergence(hist_eq, perf_eq, out_dir, "GA"),
        plot_algorithm_convergence(hist_eq, perf_eq, out_dir, "MA"),
        plot_cost_makespan_bars(perf_eq, out_dir),
        plot_utilization(perf_eq, out_dir),
        plot_runtime(perf_eq, out_dir),
        plot_ga_vs_ma(perf_df, out_dir),
    ]
    sweep_file = results_dir / "parameter_sweep.csv"
    if sweep_file.exists():
        sweep_df = pd.read_csv(sweep_file)
        paths.extend([
            plot_parameter_effects(sweep_df, out_dir, "GA"),
            plot_parameter_effects(sweep_df, out_dir, "MA"),
        ])
    paths = [p for p in paths if p is not None]
    for p in paths:
        print(f"Saved plot: {p}")
    return paths


if __name__ == "__main__":
    generate_all_plots()
