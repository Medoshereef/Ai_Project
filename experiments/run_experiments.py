"""Run all algorithms and collect performance evaluation results."""

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from environment import fitness, generate_tasks, get_servers, simulate
from algorithms.ga import GAConfig, run_ga
from algorithms.ma import MAConfig, run_ma
from baselines.heuristics import run_all_baselines

from experiments.config import (
    TASK_SIZES,
    SEEDS,
    ALPHAS,
    RESULTS_DIR
)


POPULATION_SIZE = 40
GENERATIONS = 300
ELITISM = 2
EVALUATION_BUDGET = 6000
TIME_BUDGET_BY_SIZE = {20: 0.14, 50: 0.30, 100: 0.60, 200: 1.05}

LOCAL_SEARCH_RATE = 0.1
LOCAL_SEARCH_STEPS = 3


def evaluate_solution(tasks, servers, result):
    """Calculate performance metrics for one algorithm."""

    allocation = result["best_allocation"]
    simulation = simulate(tasks, servers, allocation)

    schedule = simulation["schedule"]

    avg_completion_time = (
        sum(item["finish_time"] for item in schedule) / len(schedule)
        if schedule else 0
    )

    avg_waiting_time = (
        sum(item["waiting_time"] for item in schedule) / len(schedule)
        if schedule else 0
    )

    return {
        "makespan": simulation["makespan"],
        "total_cost": simulation["total_cost"],
        "avg_completion_time": avg_completion_time,
        "avg_waiting_time": avg_waiting_time,
        "cpu_utilization": simulation["cpu_utilization"],
        "ram_utilization": simulation["ram_utilization"],
        "unallocated": simulation["unallocated"],
        "runtime": result["runtime"],
        "evaluations": result.get("evaluations", 1),
        "fitness": result["best_fitness"],
    }


def _append_results(perf_rows, hist_rows, budget_mode, task_count, seed, alpha, algorithms, tasks, servers):
    for name, result in algorithms.items():
        metrics = evaluate_solution(tasks, servers, result)
        perf_rows.append({
            "budget_mode": budget_mode,
            "task_count": task_count,
            "seed": seed,
            "alpha": alpha,
            "algorithm": name,
            **metrics,
        })
        for generation, fitness_value in enumerate(result["history"]):
            hist_rows.append({
                "budget_mode": budget_mode,
                "task_count": task_count,
                "seed": seed,
                "alpha": alpha,
                "algorithm": name,
                "generation": generation,
                "fitness": fitness_value,
            })


def _run_combo(job):
    """Execute baselines, GA, and MA under both equal-evaluations and equal-runtime budgets."""
    task_count, seed, alpha, tasks, servers, time_ref, cost_ref, cached_baselines = job
    mutation_rate = min(0.05, 2.0 / max(1, task_count))
    time_budget = TIME_BUDGET_BY_SIZE.get(task_count, max(0.15, 0.0055 * task_count))

    perf_rows = []
    hist_rows = []

    # 1. Equal-evaluations comparison (baselines + GA + MA at EVALUATION_BUDGET).
    eq_eval_algs = {}
    for name, res in cached_baselines.items():
        fit = fitness(tasks, servers, res["best_allocation"], time_ref, cost_ref, alpha)
        eq_eval_algs[name] = {
            "best_allocation": res["best_allocation"],
            "best_fitness": fit,
            "history": [fit],
            "runtime": res["runtime"],
            "evaluations": 1,
        }

    eq_eval_algs["GA"] = run_ga(
        tasks,
        servers,
        GAConfig(
            population_size=POPULATION_SIZE,
            generations=GENERATIONS,
            crossover_rate=0.8,
            mutation_rate=mutation_rate,
            tournament_k=3,
            elitism=ELITISM,
            alpha=alpha,
            seed=seed,
            max_evaluations=EVALUATION_BUDGET,
        ),
        time_ref,
        cost_ref,
    )
    eq_eval_algs["MA"] = run_ma(
        tasks,
        servers,
        MAConfig(
            population_size=POPULATION_SIZE,
            generations=GENERATIONS,
            crossover_rate=0.8,
            mutation_rate=mutation_rate,
            tournament_k=3,
            elitism=ELITISM,
            alpha=alpha,
            seed=seed,
            max_evaluations=EVALUATION_BUDGET,
            local_search_rate=LOCAL_SEARCH_RATE,
            local_search_steps=LOCAL_SEARCH_STEPS,
        ),
        time_ref,
        cost_ref,
    )
    _append_results(perf_rows, hist_rows, "equal_evaluations", task_count, seed, alpha, eq_eval_algs, tasks, servers)

    # 2. Equal-runtime comparison (GA + MA at TIME_BUDGET_BY_SIZE[task_count]).
    eq_time_algs = {
        "GA": run_ga(
            tasks,
            servers,
            GAConfig(
                population_size=POPULATION_SIZE,
                generations=10000,
                crossover_rate=0.8,
                mutation_rate=mutation_rate,
                tournament_k=3,
                elitism=ELITISM,
                alpha=alpha,
                seed=seed,
                max_evaluations=None,
                max_runtime=time_budget,
            ),
            time_ref,
            cost_ref,
        ),
        "MA": run_ma(
            tasks,
            servers,
            MAConfig(
                population_size=POPULATION_SIZE,
                generations=10000,
                crossover_rate=0.8,
                mutation_rate=mutation_rate,
                tournament_k=3,
                elitism=ELITISM,
                alpha=alpha,
                seed=seed,
                max_evaluations=None,
                max_runtime=time_budget,
                local_search_rate=LOCAL_SEARCH_RATE,
                local_search_steps=LOCAL_SEARCH_STEPS,
            ),
            time_ref,
            cost_ref,
        ),
    }
    _append_results(perf_rows, hist_rows, "equal_runtime", task_count, seed, alpha, eq_time_algs, tasks, servers)

    return perf_rows, hist_rows


def main():

    results_dir = Path(RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)

    performance_rows = []
    history_rows = []

    jobs = []
    for task_count in TASK_SIZES:

        for seed in SEEDS:

            tasks = generate_tasks(task_count, seed=seed)
            servers = get_servers()

            # Run baselines once per (task_count, seed) and cache allocations + references.
            cached_baselines = run_all_baselines(tasks, servers, seed=seed)

            time_ref = max(
                simulate(
                    tasks,
                    servers,
                    cached_baselines["min_time"]["best_allocation"]
                )["makespan"],
                1e-9
            )

            cost_ref = max(
                simulate(
                    tasks,
                    servers,
                    cached_baselines["min_cost"]["best_allocation"]
                )["total_cost"],
                1e-9
            )

            for alpha in ALPHAS:
                jobs.append((task_count, seed, alpha, tasks, servers, time_ref, cost_ref, cached_baselines))

    runs_per_combo = (len(cached_baselines) + 2 if jobs else 7) + 2
    total_experiments = len(jobs) * runs_per_combo
    completed = 0

    print("Starting Cloud Resource Allocation Experiments...")
    print(f"Total algorithm runs: {total_experiments}")
    print(f"Equal evaluations budget: {EVALUATION_BUDGET} | Equal runtime budgets (s): {TIME_BUDGET_BY_SIZE}")
    print("-" * 60)

    max_workers = min(8, os.cpu_count() or 1, len(jobs)) if jobs else 1
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for perf_rows, hist_rows in executor.map(_run_combo, jobs):
            performance_rows.extend(perf_rows)
            history_rows.extend(hist_rows)
            for row in perf_rows:
                completed += 1
                print(
                    f"[{completed}/{total_experiments}] "
                    f"Mode: {row['budget_mode']} | "
                    f"Tasks: {row['task_count']} | "
                    f"Seed: {row['seed']} | "
                    f"Alpha: {row['alpha']} | "
                    f"Algorithm: {row['algorithm']} | "
                    f"Makespan: {row['makespan']:.2f} | "
                    f"Runtime: {row['runtime']:.2f}s"
                )

    if not performance_rows:
        raise RuntimeError("No experiment results were generated.")

    # Save performance results.
    performance_file = results_dir / "performance_results.csv"

    with open(
        performance_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=performance_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(performance_rows)

    # Save convergence history.
    history_file = results_dir / "convergence_history.csv"

    with open(
        history_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(history_rows)

    print("\n" + "=" * 60)
    print("Experiments completed successfully!")
    print(f"Total completed runs: {completed}")
    print(f"Performance results: {performance_file}")
    print(f"Convergence history: {history_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()