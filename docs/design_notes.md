# Design & Methodology Notes

## 1. Timeline Concurrency Capacity Model (`environment/simulator.py`)
- Each `Server` executes tasks concurrently up to `server.cpu_capacity` and `server.ram_capacity`.
- Tasks assigned to a server run in task order on an event-driven timeline (`heapq` min-heap of `(finish_time, cpu_required, ram_required)`): if free CPU or RAM is insufficient, the server advances time to the earliest finishing task(s) and releases their resources.
- `validate_allocation` checks structural validity and per-task server compatibility (`can_run(task, server)`), allowing 100% of generated tasks (`20..200`) to be allocated.
- `cpu_utilization` and `ram_utilization` measure time-averaged cluster utilization over `makespan` (bounded in `[0%, 100%]`).

## 2. Objective & Normalization (`environment/simulator.py::fitness`)
- Primary objective: `alpha * (makespan / time_ref) + (1 - alpha) * (total_cost / cost_ref)`.
- Unallocated tasks (`-1`) incur a **linear** per-task penalty (`1.0 + alpha * max_time / time_ref + (1 - alpha) * max_cost / cost_ref` summed per unallocated task).
- `time_ref` and `cost_ref` are computed from fully-allocated `min_time` and `min_cost` baseline schedules per `(task_count, seed)`.

## 3. Fair GA vs MA Comparison & Deliverables
- Both `run_ga` and `run_ma` share a strict `max_evaluations` budget (`EVALUATION_BUDGET = 6000` in `experiments/run_experiments.py`), with incremental 2-server delta evaluations inside `hill_climb` accounted against the budget.
- Baselines (`baselines/heuristics.py`): `random`, `round_robin`, `min_cost`, `min_time`, and `least_loaded` (LPT-style balanced greedy: tasks are placed largest-first, and each candidate placement is scored by re-simulating that server's tasks in task-index order, the same order `fitness()` uses).
- Statistical analysis (`experiments/statistical_analysis.py`): computes `mean`, `std`, `median` across 10 seeds (`0..9`) and runs paired two-sided Wilcoxon signed-rank tests (`results/wilcoxon_tests.csv`). Per-scope tests (one per task count x alpha) are Holm-corrected within each (budget mode, comparison, metric) group (`p_value_holm`, `significant_holm_0.05`). The pooled "overall" rows (`test_type = pooled_exploratory`) mix task counts and alphas and are not independent, so they are exploratory and uncorrected.
- Plots & sweeps: `analysis/plots.py` writes figures to `results/plots/` (convergence curves use fitness evaluations on the x-axis, so GA and MA are compared at equal work and every seed is present at every point); `experiments/parameter_sweep.py` writes `results/parameter_sweep.csv`.

## 4. Known Limitations (state these in the report)
- **Task order is fixed to task index.** An allocation only says *which* server runs each task; `fitness()` and `simulate()` always run a server's tasks in index order with a first-in-first-out queue, so order is not something the GA/MA can optimise and a large early task can block smaller ones behind it. Any heuristic must score placements in this same order (see `least_loaded`).
- **Cost ignores concurrency.** Cost is the sum of each task's own runtime times its server's rate, so it depends only on which server each task uses, not on overlap or task order.
- **Alpha = 0 is trivial.** The cost-only optimum is every task on its cheapest feasible server, which is exactly the `min_cost` baseline (fitness 1.0 by construction, since `cost_ref` comes from that baseline). In the saved results MA reached 1.0000 in every run and GA averaged 1.0043 (max 1.0189), so alpha = 0 rows say little about GA vs MA. Treat alpha = 0.5 and 1.0 as the informative settings.
- **References are heuristic, not bounds.** `time_ref` and `cost_ref` come from the `min_time` and `min_cost` baselines, so fitness can fall below 1 (alpha = 1 averages about 0.9). Compare fitness only within the same (task count, seed, alpha).
- **Equal evaluations is not equal compute.** `hill_climb` re-simulates only two servers per move but counts each move as one evaluation. In the saved equal-evaluations runs MA used about 80% of GA's wall-clock time (0.79-0.84 across task counts), so this budget is, if anything, conservative for MA; report runtimes next to fitness.
- **Equal runtime is machine-dependent.** The wall-clock budgets (`TIME_BUDGET_BY_SIZE`, 0.14-1.05 s) were run in parallel worker processes, so results vary with hardware and load and cannot be reproduced exactly. In the saved runs MA completed about 1.35-1.39x as many counted evaluations as GA in the same time. Use `equal_evaluations` as the primary comparison and `equal_runtime` as supporting evidence only.
- **Convergence history is per generation.** Histories store one value per generation, so the evaluations axis in the convergence plot spreads generations evenly between the initial population and the final count: exact for GA, approximate for MA.
- **Small sample.** 10 seeds per scope: the smallest possible two-sided Wilcoxon p-value is about 0.002, and 120 pooled pairs share the same 10 task sets per size, so they are not independent.
