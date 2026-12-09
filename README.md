# Project 24 – Cloud Resource Allocation using GA and MA
AI310 / CS361 – Fall 2026

Allocate tasks (CPU, RAM, workload) to servers to minimise **makespan and cost**.
An individual is `allocation: list[int]`: `allocation[i]` = server index of task `i` (`-1` = unallocated).
`environment/simulator.py::fitness(...)` is the objective (lower is better).

## Structure
```
environment/   Task, Server, simulator + fitness   (provided - tell the team before changing)
algorithms/    operators.py, ga.py, ma.py, local_search.py
baselines/     random, round-robin, first-fit, greedy heuristics
experiments/   config.py, run_experiments.py, parameter_sweep.py
analysis/      plots.py
results/       generated CSVs/plots (git-ignored)
tests/         pytest
docs/          report outline, literature notes
main.py        demo entry point
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
pytest
```

## Team workflow
- One branch per feature: `git checkout -b feature/ga`, then open a Pull Request into `main`.
- Never commit directly to `main`.
- Every algorithm returns `{'best_allocation','best_fitness','history','runtime','evaluations'}`.

## Suggested task split (6 people)
| Member | Task |
|---|---|
| 1 | GA core (`algorithms/ga.py`, `operators.py`) |
| 2 | MA + local search (`ma.py`, `local_search.py`) |
| 3 | Baselines (`baselines/heuristics.py`) |
| 4 | Experiments + parameter sweeps (`experiments/`) |
| 5 | Plots & analysis (`analysis/`), tests |
| 6 | Literature review + report (`docs/`) |