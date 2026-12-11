"""Controlled one-factor GA/MA parameter comparisons."""

from concurrent.futures import ProcessPoolExecutor
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from pathlib import Path

import pandas as pd

from algorithms.ga import GAConfig, run_ga
from algorithms.ma import MAConfig, run_ma
from baselines.heuristics import run_all_baselines
from environment import generate_tasks, get_servers, simulate
from experiments.config import RESULTS_DIR


SWEEP_TASK_SIZES = [50, 100]
SWEEP_SEEDS = [0, 1, 2, 3, 4]
SWEEP_EVAL_BUDGET = 4000
SWEEP_ALPHA = 0.5


def _variants(algorithm):
    """Build one-factor-at-a-time settings around a documented default."""
    common = {
        "population_size": 40,
        "mutation_rate": 0.02,
        "tournament_k": 3,
        "selection_method": "tournament",
        "crossover_method": "uniform",
        "mutation_method": "random",
        "survivor_method": "generational",
        "elitism": 2,
    }
    groups = [
        ("population_size", (20, 40, 60)),
        ("selection_method", ("tournament", "roulette", "rank")),
        ("crossover_method", ("uniform", "one_point", "two_point")),
        ("mutation_method", ("random", "swap")),
        ("mutation_rate", (0.01, 0.02, 0.05)),
        ("survivor_method", ("generational", "plus")),
        ("elitism", (0, 2, 5)),
    ]
    if algorithm == "GA":
        groups.append(("tournament_k", (2, 3, 5)))
    else:
        common.update({"local_search_rate": 0.1, "local_search_steps": 3})
        groups.extend([
            ("local_search_rate", (0.0, 0.05, 0.1, 0.2)),
            ("local_search_steps", (1, 3, 5)),
        ])

    variants = []
    for parameter, values in groups:
        for value in values:
            kwargs = {**common, parameter: value}
            variants.append((parameter, value, kwargs))
    return variants


def _run_sweep_job(job):
    (
        algorithm,
        parameter,
        parameter_value,
        task_count,
        seed,
        tasks,
        servers,
        time_ref,
        cost_ref,
        kwargs,
    ) = job

    common = {
        "alpha": SWEEP_ALPHA,
        "seed": seed,
        "max_evaluations": SWEEP_EVAL_BUDGET,
        "generations": 10000,
        **kwargs,
    }
    if algorithm == "GA":
        result = run_ga(tasks, servers, GAConfig(**common), time_ref, cost_ref)
    else:
        result = run_ma(tasks, servers, MAConfig(**common), time_ref, cost_ref)

    simulation = simulate(tasks, servers, result["best_allocation"])
    return {
        "algorithm": algorithm,
        "parameter": parameter,
        "value": str(parameter_value),
        "task_count": task_count,
        "seed": seed,
        "fitness": result["best_fitness"],
        "makespan": simulation["makespan"],
        "total_cost": simulation["total_cost"],
        "runtime": result["runtime"],
        "evaluations": result["evaluations"],
    }


def run_parameter_sweep(results_dir=RESULTS_DIR) -> pd.DataFrame:
    """Run matched one-factor comparisons on the same workloads and evaluation budget."""
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    jobs = []

    for task_count in SWEEP_TASK_SIZES:
        for seed in SWEEP_SEEDS:
            tasks = generate_tasks(task_count, seed=seed)
            servers = get_servers()
            baselines = run_all_baselines(tasks, servers)
            time_ref = max(simulate(tasks, servers, baselines["min_time"]["best_allocation"])["makespan"], 1e-9)
            cost_ref = max(simulate(tasks, servers, baselines["min_cost"]["best_allocation"])["total_cost"], 1e-9)

            for algorithm in ("GA", "MA"):
                for parameter, value, kwargs in _variants(algorithm):
                    jobs.append((
                        algorithm, parameter, value, task_count, seed,
                        tasks, servers, time_ref, cost_ref, kwargs,
                    ))

    max_workers = min(max(1, (os.cpu_count() or 2) // 2), 6, len(jobs)) if jobs else 1
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        rows = list(executor.map(_run_sweep_job, jobs))

    results = pd.DataFrame(rows)
    out_file = results_dir / "parameter_sweep.csv"
    results.to_csv(out_file, index=False)

    summary = (
        results.groupby(["algorithm", "parameter", "value", "task_count"])
        [["fitness", "makespan", "total_cost", "runtime"]]
        .mean()
        .reset_index()
    )
    print(f"Parameter sweep saved to: {out_file}")
    print(summary.to_string(index=False))
    return results


if __name__ == "__main__":
    run_parameter_sweep()
