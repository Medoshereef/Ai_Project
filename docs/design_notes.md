# Design and Methodology Notes

## Workload and server model

- `generate_tasks(n, seed)` creates reproducible independent tasks. CPU demand is sampled from 1, 2, 4, or 8 cores; RAM from 1, 2, 4, 8, or 16 GB; and workload from 500 to 20,000 work units.
- `get_servers()` returns five heterogeneous server types. Their CPU capacities are 2, 4, 8, 12, and 16 cores; RAM capacities are 4, 8, 16, 24, and 32 GB; processing speeds and per-second prices increase with capacity.
- The largest server fits every generated task. The environment is synthetic and deterministic for a fixed seed; it is not a trace from a production cloud.

## State encoding and simulation

- A chromosome is an integer list of length `n_tasks`. Gene `i` is the index of the server assigned to task `i`. `-1` is reserved for unallocated tasks.
- Every assigned task must fit its server's individual CPU and RAM capacity. Several tasks may overlap when the server has enough remaining capacity.
- Tasks are submitted in task-index order. Each server starts a task immediately when its CPU and RAM allow it; otherwise, it waits for the earliest running task to finish and release resources. Reordering, migration, failures, deadlines, networking, energy use, and dynamic arrivals are outside the model.
- The simulator uses an event queue, so task duration and cost are measured from each task's workload and selected server speed. Total cost is the sum of task execution time times that server's rate.

## Objective function

The minimized scalar objective is

`fitness = α × makespan / time_ref + (1 − α) × total_cost / cost_ref + unallocated_penalty`.

`time_ref` is the makespan of the minimum-makespan greedy schedule and `cost_ref` is the cost of the minimum-cost greedy schedule on the same task set. These reference values are normalization scales, not proven lower bounds. The per-task unallocated penalty is positive and linear. Results are comparable within the same task count, seed, and α.

## GA and MA design

- Parent selection options: tournament (default, size 3), roulette selection for the minimization score, and rank selection.
- Crossover options: uniform (default), one-point, and two-point.
- Mutation options: random feasible server reassignment (default) and feasible task-gene swap.
- Survivor options: generational replacement with configurable elitism, and μ+λ selection that chooses the best population-size subset from parents and offspring.
- The MA has the same evolutionary pipeline as the GA. It hill-climbs the best configured fraction of children, testing feasible one-task server moves and task swaps, and retains a change only when it improves the objective.
- Both algorithms can stop at a maximum candidate-evaluation count or a runtime limit. The main study uses a fixed candidate-evaluation budget for the primary comparison; wall-clock comparisons are supplementary.

## Experiment design

- Main comparison: 20, 50, 100, and 200 tasks; seeds 0–9; α ∈ {0, 0.5, 1}; 6,000 candidate evaluations for each GA and MA run.
- Runtime comparison: the same task sets and objective weights, with a task-size-specific wall-clock limit.
- Baselines: minimum-cost and minimum-completion-time greedy schedules. The minimum-cost baseline is optimal for α = 0 under this model; the minimum-time baseline is optimal for α = 1 only relative to its own greedy reference.
- Parameter study: 50 and 100 tasks; seeds 0–4; α = 0.5; 4,000 candidate evaluations. It varies population size, parent-selection method, tournament size, crossover type, mutation type and rate, survivor method, elitism, and MA local-search rate and steps one factor at a time.
- Statistical analysis reports means, standard deviations, medians, paired Wilcoxon signed-rank comparisons, and Holm correction within each comparison/metric family across task-size × α scopes. Pooled rows combine scopes and are exploratory.

## Limitations to state in the report

- Synthetic task demands and five fixed server types limit claims about production systems.
- The simulator does not model network transfer, energy, service-level deadlines, task dependencies, failures, price variation, server startup, dynamic requests, or task migration.
- Task order is fixed by index, so an allocation chromosome cannot optimize execution order.
- Cost is based on the chosen server and task duration; overlap does not change the bill.
- α = 0 is a degenerate cost-only setting: the minimum-cost baseline defines `cost_ref` and has fitness 1 by construction. The α = 0.5 and α = 1 results are more useful for comparing schedules.
- A fixed evaluation count does not guarantee equal CPU work: the MA's local search evaluates a neighborhood incrementally. Report runtime with fitness. Runtime-limited comparisons depend on machine load and hardware.
- Five seeds in the parameter study support exploratory comparisons but are not enough for broad claims about small differences.
