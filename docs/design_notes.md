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
- Baselines (`baselines/heuristics.py`): `random`, `round_robin`, `min_cost`, `min_time`, and `least_loaded` (LPT-style balanced greedy).
- Statistical analysis (`experiments/statistical_analysis.py`): computes `mean`, `std`, `median` across 10 seeds (`0..9`) and runs paired two-sided Wilcoxon signed-rank tests (`results/wilcoxon_tests.csv`).
- Plots & sweeps: `analysis/plots.py` writes figures to `results/plots/`; `experiments/parameter_sweep.py` writes `results/parameter_sweep.csv`.
