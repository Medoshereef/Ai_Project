# Project 24 — Cloud Resource Allocation with GA and MA

AI310 / CS361 Artificial Intelligence · Fall 2026 · Team 61

This project models independent cloud tasks and heterogeneous servers, then compares a Genetic Algorithm (GA) and a Memetic Algorithm (MA) for assigning each task to a server. Two greedy baselines (minimum cost and minimum completion time) are used as references. The objective combines normalized makespan and execution cost. A Streamlit web interface lets a user configure a workload and inspect the resulting assignments, metrics, and convergence curves.

## Requirements

Python 3.10 or later. Dependencies are listed in `requirements.txt`: numpy, pandas, matplotlib, scipy, pytest, streamlit, altair.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate`.

## Run the application (GUI)

From this folder:

```powershell
streamlit run app.py
```

The sidebar accepts:

- Workload: number of tasks (5–200), random seed, time–cost weight α, and which algorithms to run.
- GA/MA parameters: population size, number of generations, mutation rate, crossover rate, parent-selection method (and tournament size), crossover method, mutation method, survivor method, elitism.
- MA only: local-search rate and local-search steps.

Results appear in four tabs: **Algorithm Comparison**, **Task Allocation**, **GA / MA Convergence**, and **Resource Details**. The comparison table can be downloaded as CSV. The metrics include fitness, makespan, total cost, CPU/RAM utilization, runtime, evaluation count, and unallocated tasks.

Note: the GUI runs a fixed number of generations and has no evaluation-budget setting. Its default values (for example population 30, mutation rate 0.05) are for interactive use and differ from the experiment defaults below. Equal-budget comparisons are made by the experiment scripts.

## Terminal demo

```powershell
python main.py
```

Runs both baselines, the GA, and the MA on 10 tasks (seed 42, α = 0.5) and prints makespan, cost, unallocated tasks, fitness, and runtime for each.

## Reproduce the experiments

Run from this folder, in this order:

```powershell
python -m experiments.run_experiments
python -m experiments.parameter_sweep
python -m experiments.statistical_analysis
python -m analysis.plots
```

- `run_experiments` uses task counts 20, 50, 100, and 200; seeds 0–9; α ∈ {0, 0.5, 1}; and 6,000 candidate evaluations per GA/MA run (equal-evaluation comparison). It also runs a task-size-specific equal-runtime comparison as supporting evidence. Settings are in `experiments/config.py`.
- `parameter_sweep` changes one factor at a time (population size, selection, crossover, mutation, survivor method, elitism, and MA local-search rate and steps) on 50 and 100 tasks, five matched seeds, α = 0.5, and 4,000 evaluations.
- `statistical_analysis` computes means, standard deviations, and medians, and paired two-sided Wilcoxon signed-rank tests with Holm correction.
- `analysis.plots` generates the figures in `results/plots/` from the CSV files.

Outputs are saved in `results/`; rerunning a script overwrites its files. Wall-clock times depend on the machine.

## Run the tests

```powershell
python -m pytest
```

The suite (23 tests in `tests/`) covers the simulator, the objective and unallocated-task penalty, operator feasibility, hill climbing, equal budgets for GA and MA, the experiment pipeline, plot generation, and the Holm correction.

## Model and algorithms

- An individual is a list of server indices: `allocation[i]` is the server assigned to task `i`; `-1` means unallocated.
- Tasks are independent and processed in task-index order. Each server runs as many tasks concurrently as its CPU and RAM capacities allow, using a first-in, first-out queue. A task that does not fit waits for the earliest finishing work to release capacity.
- Each task must fit the assigned server's CPU and RAM capacity.
- The objective minimizes `α × makespan / time_ref + (1 − α) × cost / cost_ref`, plus a linear penalty per unallocated task. `time_ref` and `cost_ref` come from the two greedy baselines on the same task set.
- GA: tournament, rank, and roulette parent selection; uniform, one-point, and two-point crossover; random-reassignment and swap mutation; repair of invalid genes; generational (with elitism) or μ+λ survivor selection.
- MA: the same operators as the GA, then bounded hill climbing on the best fraction of children each generation (single-task moves and bottleneck swaps, guided by α).
- Baselines: greedy minimum-cost and greedy minimum-completion-time allocation.

## Project layout

```text
app.py            Streamlit comparison interface
main.py           terminal demonstration
algorithms/       GA (ga.py), MA (ma.py), local search, and operators
analysis/         plot generation (plots.py)
baselines/        minimum-cost and minimum-time greedy allocators
docs/             project report (PDF), design notes, outline, rubric map, diagrams
environment/      task/server models, simulator, and objective
experiments/      experiment runner, parameter sweep, statistics, config
results/          generated CSV files and plots
tests/            pytest suite
```

## Documentation

The full report (problem definition, literature review, encoding and fitness, algorithms, experiments, results, limitations, references) is `docs/Cloud_Resource_Allocation_Report_Team61.pdf`. Diagrams (block, flowcharts, use-case, class, sequence) are in `docs/flowcharts/`.

## Limitations

The simulator is synthetic and static: no task dependencies, network transfer, energy, failures, deadlines, or dynamic arrivals. Results describe this model, not production cloud performance.