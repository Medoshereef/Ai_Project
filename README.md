# Project 24 — Cloud Resource Allocation with GA and MA

AI310 / CS361 Artificial Intelligence · Fall 2026

This project models independent cloud tasks and heterogeneous servers, then compares a Genetic Algorithm (GA) and a Memetic Algorithm (MA) for assigning each task to a server. The objective combines normalized makespan and execution cost. A desktop interface lets a user configure a workload and inspect the resulting assignments, metrics, and convergence curves.

## Run the application

Use Python 3.10 or later. From this folder, install the listed dependencies and start the GUI:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python gui.py
```

The GUI compares the GA and MA with minimum-cost and minimum-makespan greedy baselines. It accepts a task count, seed, objective weight, population size, generation limit, evaluation budget, crossover and mutation rates, and MA local-search settings. Outputs include fitness, makespan, total cost, utilization, runtime, evaluation count, unallocated tasks, the task-to-server mapping, a convergence chart, and CSV export.

For a short terminal demonstration, run `python main.py`.

## Reproduce the experiments

Run the main experiment suite, statistical analysis, plots, and controlled parameter sweeps from this folder:

```powershell
python -m experiments.run_experiments
python -m experiments.statistical_analysis
python -m experiments.parameter_sweep
python -m analysis.plots
```

The main suite uses task counts 20, 50, 100, and 200; 10 fixed seeds; objective weights 0, 0.5, and 1; and 6,000 candidate evaluations for the primary GA/MA comparison. It also reports an equal-runtime comparison as supporting evidence. Parameter sweeps use 50 and 100 tasks, five matched seeds, α = 0.5, and 4,000 candidate evaluations.

Generated CSV files and figures are saved under `results/`. The supplied results are reproducible artifacts of the included experiment scripts; rerunning the scripts overwrites those files.

## Model and algorithms

- An individual is a list of server indices: `allocation[i]` is the server assigned to task `i`; `-1` means unallocated.
- Tasks are independent and considered in task-index order. Each server runs as many tasks concurrently as its CPU and RAM capacities allow, using a first-in, first-out queue.
- Each task must fit the assigned server's per-task CPU and RAM capacity. Tasks that cannot overlap wait for the earliest finishing work to release capacity.
- The objective minimizes `α × normalized makespan + (1 − α) × normalized cost`, with a per-task penalty for unallocated work.
- The GA supports tournament, rank, and roulette parent selection; uniform, one-point, and two-point crossover; random reassignment and feasible swap mutation; and generational or μ+λ survivor selection.
- The MA uses the same population-based operators, then applies bounded hill climbing to the best fraction of children in each generation.
- Greedy baselines allocate by execution cost or projected completion time.

See [the final report](docs/final_report.md) for the problem definition, literature review, encoding and fitness, algorithms, experimental design, results, limitations, and references.

## Project layout

```text
algorithms/       GA, MA, local search, and evolutionary operators
analysis/         convergence, performance, and parameter-effect plots
baselines/        minimum-cost and minimum-makespan greedy allocators
docs/             final report, design notes, and outline
environment/      task/server models, simulator, and objective
experiments/      main experiment runner, parameter sweep, and statistics
gui.py            desktop comparison interface
main.py           terminal demonstration
results/          generated metrics, statistics, and plots
tests/            project test suite
```
