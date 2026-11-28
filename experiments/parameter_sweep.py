"""Compare GA/MA parameter settings (population size, mutation rate, selection, local search steps)."""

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
SWEEP_SEEDS = [0, 1, 2]
SWEEP_EVAL_BUDGET = 4000
SWEEP_ALPHA = 0.5


def _run_sweep_job(job):
    (
        alg,
        param_group,
        param_value,
        task_count,
        seed,
        tasks,
        servers,
        time_ref,
        cost_ref,
        kwargs,
    ) = job

    if alg == "GA":
        cfg = GAConfig(
            alpha=SWEEP_ALPHA,
            seed=seed,
            max_evaluations=SWEEP_EVAL_BUDGET,
            generations=200,
            **kwargs,
        )
        res = run_ga(tasks, servers, cfg, time_ref, cost_ref)
    else:
        cfg = MAConfig(
            alpha=SWEEP_ALPHA,
            seed=seed,
            max_evaluations=SWEEP_EVAL_BUDGET,
            generations=200,
            **kwargs,
        )
        res = run_ma(tasks, servers, cfg, time_ref, cost_ref)

    sim = simulate(tasks, servers, res["best_allocation"])
    return {
        "algorithm": alg,
        "parameter": param_group,
        "value": str(param_value),
        "task_count": task_count,
        "seed": seed,
        "fitness": res["best_fitness"],
        "makespan": sim["makespan"],
        "total_cost": sim["total_cost"],
        "runtime": res["runtime"],
        "evaluations": res["evaluations"],
    }


def run_parameter_sweep(results_dir=RESULTS_DIR) -> pd.DataFrame:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    ga_variants = [
        ("population_size", pop, {"population_size": pop, "mutation_rate": 0.02, "tournament_k": 3})
        for pop in (20, 40, 60)
    ] + [
        ("mutation_rate", rate, {"population_size": 40, "mutation_rate": rate, "tournament_k": 3})
        for rate in (0.01, 0.02, 0.05)
    ] + [
        ("tournament_k", k, {"population_size": 40, "mutation_rate": 0.02, "tournament_k": k})
        for k in (2, 3, 5)
    ]

    ma_variants = [
        ("population_size", pop, {"population_size": pop, "mutation_rate": 0.02, "tournament_k": 3, "local_search_rate": 0.1, "local_search_steps": 3})
        for pop in (20, 40, 60)
    ] + [
        ("local_search_rate", lsr, {"population_size": 40, "mutation_rate": 0.02, "tournament_k": 3, "local_search_rate": lsr, "local_search_steps": 3})
        for lsr in (0.05, 0.1, 0.2)
    ] + [
        ("local_search_steps", steps, {"population_size": 40, "mutation_rate": 0.02, "tournament_k": 3, "local_search_rate": 0.1, "local_search_steps": steps})
        for steps in (1, 3, 5)
    ]

    jobs = []
    for task_count in SWEEP_TASK_SIZES:
        for seed in SWEEP_SEEDS:
            tasks = generate_tasks(task_count, seed=seed)
            servers = get_servers()
            baselines = run_all_baselines(tasks, servers, seed=seed)
            time_ref = max(simulate(tasks, servers, baselines["min_time"]["best_allocation"])["makespan"], 1e-9)
            cost_ref = max(simulate(tasks, servers, baselines["min_cost"]["best_allocation"])["total_cost"], 1e-9)

            for param_group, param_value, kwargs in ga_variants:
                jobs.append(("GA", param_group, param_value, task_count, seed, tasks, servers, time_ref, cost_ref, kwargs))
            for param_group, param_value, kwargs in ma_variants:
                jobs.append(("MA", param_group, param_value, task_count, seed, tasks, servers, time_ref, cost_ref, kwargs))

    max_workers = min(max(1, (os.cpu_count() or 2) // 2), 6, len(jobs)) if jobs else 1
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        rows = list(executor.map(_run_sweep_job, jobs))

    df = pd.DataFrame(rows)
    out_file = results_dir / "parameter_sweep.csv"
    df.to_csv(out_file, index=False)

    summary = (
        df.groupby(["algorithm", "parameter", "value", "task_count"])[["fitness", "makespan", "total_cost", "runtime"]]
        .mean()
        .reset_index()
    )
    print(f"Parameter sweep saved to: {out_file}")
    print(summary.to_string(index=False))
    return df


if __name__ == "__main__":
    run_parameter_sweep()
