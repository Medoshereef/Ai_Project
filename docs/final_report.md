# Cloud Resource Allocation with Genetic and Memetic Algorithms

**AI310 / CS361 Artificial Intelligence · Fall 2026**  
**Project 24 · Mainstream Programme**  
## Abstract

This project studies static allocation of independent cloud tasks to heterogeneous servers. A Python event-driven simulator models CPU and RAM limits, concurrent task execution, makespan, and usage cost. A Genetic Algorithm (GA) searches task-to-server assignments; a Memetic Algorithm (MA) adds bounded local search to selected offspring. The two methods are compared with minimum-cost and minimum-completion-time greedy schedules over four workload sizes and ten reproducible seeds. A weighted objective combines normalized makespan and execution cost. The project also studies how selection, crossover, mutation, population size, local search, survivor replacement, and elitism affect solution quality under a common candidate-evaluation budget. The environment is synthetic, so the findings describe this model rather than production cloud performance.

## 1. Problem definition

Cloud providers must assign work to machines with different speeds, prices, and resource capacities. A placement that minimizes task cost may produce a long schedule; a placement that minimizes completion time may rely on expensive servers. This project formulates resource allocation as a search over task-to-server assignments and compares the balance found by a GA and an MA.

Let `T = {t₁, …, tₙ}` be independent tasks and `S = {s₁, …, sₘ}` be heterogeneous servers. Each task `tᵢ` has CPU demand `cpuᵢ`, RAM demand `ramᵢ`, and work `wᵢ`. Each server `sⱼ` has CPU capacity `CPUⱼ`, RAM capacity `RAMⱼ`, processing speed `vⱼ`, and price rate `cⱼ` per second. A solution assigns each task to one server, represented by `xᵢ ∈ {0, …, m−1}`. The code reserves `−1` for an unallocated task and adds a penalty for that case.

An individual task may run on a server only if its CPU and RAM demands fit that server. Tasks assigned to a server may run concurrently while their combined active demands fit its capacities. When the next task in the fixed task-index order cannot start, the simulator advances time to the earliest completion and releases that task's resources. Task duration on server `j` is `pᵢⱼ = wᵢ / vⱼ`.

The schedule makespan is the latest task finish time. Total cost is the sum of each task's execution duration multiplied by the selected server's price rate. The scalar minimization objective is

```text
F(x) = α × makespan(x) / time_ref
     + (1 − α) × cost(x) / cost_ref
     + unallocated_penalty(x)
```

`time_ref` is the makespan of the minimum-time greedy baseline; `cost_ref` is the cost of the minimum-cost greedy baseline on the same task set. They are normalization scales, not proven global lower bounds. `α = 0` emphasizes cost, `α = 0.5` balances cost and time, and `α = 1` emphasizes makespan. The unallocated-task penalty is positive and linear in the number of unallocated tasks.

### Assumptions and scope

Tasks are independent, all task demands and server properties are known before optimization, the task submission order is fixed by task index, and the server pool does not change during a run. The simulator does not model task dependencies, network transfer, energy, server startup, failure, service-level deadlines, dynamic arrivals, or task migration. It is a teaching model rather than a production cloud simulator.

## 2. Main functionality and architecture

The application creates a seeded workload, calculates two greedy reference schedules, runs GA and MA with the same objective weight and candidate-evaluation budget, and reports schedule and optimization metrics. The GUI lets the user change workload size, seed, objective weight, population, generation limit, evaluation budget, crossover and mutation rates, and MA local-search controls. It displays the schedules, convergence curves, and a metrics table, and exports the comparison as CSV.

```mermaid
flowchart LR
    A[Workload inputs and seed] --> B[Generate tasks and servers]
    B --> C[Greedy minimum-cost baseline]
    B --> D[Greedy minimum-time baseline]
    C --> E[Set objective reference values]
    D --> E
    E --> F[GA: selection, crossover, mutation, replacement]
    E --> G[MA: GA operators plus local search]
    F --> H[Event-driven simulator and fitness]
    G --> H
    H --> I[Metrics, plots, allocation table, CSV]
```

The source is organized into `environment/` for task, server, simulation, and fitness logic; `algorithms/` for GA, MA, local search, and operators; `baselines/` for greedy schedules; `experiments/` and `analysis/` for data collection and figures; and `gui.py` for the desktop interface.

## 3. Related systems and literature review

### Similar systems

CloudSim is a research simulation toolkit for modeling cloud infrastructure and evaluating resource-provisioning policies. This project instead implements a small Python simulator so the task model and objective remain visible to students; it does not have CloudSim's VM, datacenter, or extensible cloud abstractions [2].

Amazon EC2 Auto Scaling maintains a desired group capacity and can adjust it through scaling policies as demand changes. This project does not launch or remove server instances; it assigns a fixed task set to a fixed server pool [7]. Kubernetes' default scheduler filters nodes that do not satisfy a Pod's requirements, scores feasible nodes, and binds a Pod to a selected node. The feasibility-and-scoring pattern is related to this project's task-server feasibility checks and objective evaluation, while Kubernetes supports a wider set of policies and cluster state [8].

### Academic literature

Chen et al. survey memetic computation and explain how population-based search can be combined with local refinement. This motivates the MA design: the GA explores broadly, then a bounded hill climb tries problem-specific assignment moves [1].

Calheiros et al. present CloudSim as a repeatable way to model cloud components and evaluate provisioning policies [2]. The project follows the use of simulation for controlled comparison but uses a much smaller custom environment, so its results cannot be treated as CloudSim or production measurements.

Pirozmand et al. study a hybrid GA and energy-conscious scheduling approach for cloud task scheduling with time and energy objectives [3]. Their work supports comparing evolutionary search with a problem-aware heuristic, while the current project optimizes makespan and monetary cost and models neither energy nor dependent tasks.

Peng et al. combine GA scheduling with MapReduce for heterogeneous cloud tasks and focus on reducing execution time [4]. This highlights the importance of workload heterogeneity and scalable scheduling. The present project uses independent tasks and a small fixed server pool; it does not implement MapReduce or task dependency graphs.

Hussain et al. propose a cost-aware quantum-inspired GA for workflow scheduling in hybrid clouds, considering cost and execution-time concerns [5]. The shared objective tradeoff is relevant, but their representation and workflow constraints are richer than the project's independent-task assignment model.

Dehury et al. evaluate a GA for makespan and resource-wastage objectives using heterogeneous cloud/fog configurations [6]. Their study illustrates the value of workload data and baseline comparisons. This project instead uses reproducible synthetic task generation and measures cost, utilization, runtime, and makespan.

Together, these studies motivate a transparent simulator, a weighted performance objective, and a controlled comparison. They also show that the project's simplified assumptions should be reported explicitly rather than generalized to all cloud deployments.

## 4. Workload and server dataset

The experiments use generated synthetic workloads rather than a public trace. For a given seed, `generate_tasks` creates the same tasks. CPU demand is selected from `{1, 2, 4, 8}` cores; RAM demand from `{1, 2, 4, 8, 16}` GB; and work is an integer from 500 to 20,000 units. Five server profiles provide CPU capacities of 2, 4, 8, 12, and 16 cores and RAM capacities of 4, 8, 16, 24, and 32 GB. Their processing speeds and prices increase with capacity.

The synthetic workload makes comparisons reproducible and includes heterogeneous task sizes. It does not reproduce arrival patterns or distributions from a production trace. Each experiment reuses the same task set and seed across algorithms so the GA/MA comparisons are paired.

## 5. State representation and objective

A chromosome is an integer vector of length `n_tasks`. Position `i` stores the server index for task `i`; `−1` indicates no assignment. For example, `[0, 2, 2, 4]` assigns tasks 0–3 to server indices 0, 2, 2, and 4. A gene is feasible when that task fits that server's per-task CPU and RAM limits. The simulator then determines when tasks can overlap according to the server's active capacity.

Initial individuals assign each task to a randomly selected feasible server. Crossover inherits server choices from parents, random mutation changes a task to another feasible server, and swap mutation exchanges the server assignments of two tasks only when both cross-assignments are feasible. Repair replaces an invalid or unallocated gene with a feasible server where one exists. Under the generated task/server settings every task fits at least one server.

The objective uses greedy reference values to put time and cost on comparable relative scales. Because these references are heuristic schedules rather than mathematical bounds, a fitness below 1 is possible. Fitness values should be compared only within the same task set, seed, and `α` value.

## 6. Genetic Algorithm

The GA starts with a population of random feasible allocations. It selects parents, applies the configured crossover with probability 0.8, mutates genes at the configured rate, repairs any invalid assignment, evaluates each candidate, and replaces the population. The default uses tournament selection with tournament size 3, uniform crossover, random reassignment mutation, generational replacement, population size 40, mutation rate 0.02, and elitism 2 in the parameter-study settings.

The implementation also supports roulette and rank parent selection; one-point and two-point crossover; swap mutation; and μ+λ survivor selection, which chooses the best `μ` solutions from parents and offspring. Elitism copies the configured number of best solutions in generational replacement. Under μ+λ replacement, the parent-offspring union itself preserves strong candidates, so the explicit elitism setting does not control replacement.

## 7. Memetic Algorithm and local search

The MA uses the same population-based operations as the GA. After it evaluates each generation's children, it chooses the best configured fraction and applies local search up to a maximum number of steps. A local move sends one task to a different individually feasible server. A swap exchanges two tasks' server assignments when both tasks fit the other server. A proposed change is retained only if the objective improves. Search stops at the step, evaluation, or runtime limit.

When the time component matters (`α ≥ 0.5`), the neighborhood concentrates on tasks on a current makespan bottleneck server. For lower `α`, it also considers assignments to cheaper servers. Candidate moves are sampled when the neighborhood is large; this limits local-search cost. The default experiment settings use a 10% local-search rate and three steps, with the parameter study varying both.

```mermaid
flowchart TD
    A[Initialize feasible population] --> B[Select parents]
    B --> C[Crossover, mutate, repair]
    C --> D[Evaluate offspring]
    D --> E{MA and selected child?}
    E -- Yes --> F[Try feasible moves and swaps]
    F --> G{Fitness improved?}
    G -- Yes --> H[Keep move and continue up to limit]
    G -- No --> I[Keep prior allocation]
    H --> J[Choose survivors]
    I --> J
    E -- No --> J
    J --> K{Budget or generation limit reached?}
    K -- No --> B
    K -- Yes --> L[Return best allocation and history]
```

## 8. Baselines and experiment design

The minimum-cost greedy baseline assigns each task to a feasible server with the lowest execution cost per task. The minimum-time greedy baseline chooses the feasible server with the earliest projected completion time using the current simulated queue state. These serve as simple reference models, not additional evolutionary optimizers.

The main study runs task counts `{20, 50, 100, 200}`, seeds `0–9`, and `α ∈ {0, 0.5, 1}`. GA and MA receive up to 6,000 candidate evaluations in the primary equal-evaluations comparison. A task-size-specific wall-clock comparison is reported as supporting evidence because wall-clock time depends on the host machine. The parameter study uses 50 and 100 tasks, five matched seeds, `α = 0.5`, and 4,000 evaluations per run.

The parameter study changes one factor at a time: population size; parent-selection method and tournament size; crossover type; mutation type and rate; survivor method; elitism; and, for MA, local-search rate and steps. Other settings are held at their documented defaults. Candidate fitness is the primary quality measure; the analysis also records makespan, cost, mean completion and waiting time, CPU and RAM utilization, runtime, evaluation count, and unallocated tasks.

The statistical script computes mean, standard deviation, and median. It uses paired two-sided Wilcoxon signed-rank comparisons on the same task seeds and applies Holm correction across task-count × `α` scopes within each comparison and metric. Pooled rows mix scopes and are exploratory; they are not used as independently corrected evidence.

## 9. Results and discussion

### Main GA/MA comparison

The main study contains 720 runs: 480 equal-evaluation runs and 240 task-size-specific equal-runtime runs. The primary comparison gives each evolutionary method 6,000 candidate evaluations, uses ten matched seeds, and covers four task counts and three objective weights. The table below pools the four task counts and ten seeds (40 observations per cell) for the equal-evaluation runs.

| α | Minimum-cost baseline | Minimum-time baseline | GA | MA |
|---:|---:|---:|---:|---:|
| 0.0 | 1.0000 | 1.3664 | 1.0043 | 1.0000 |
| 0.5 | 7.4654 | 1.1832 | 1.1282 | 1.1194 |
| 1.0 | 13.9308 | 1.0000 | 0.9198 | 0.9029 |

These are mean fitness values, where lower is better. At `α = 0`, the minimum-cost schedule defines `cost_ref`, so its fitness is 1 by construction; at `α = 1`, the minimum-time schedule defines `time_ref`. The greedy references are not proven global bounds, which is why an evolutionary fitness below 1 is possible. The `α = 0.5` setting is the useful mixed-objective comparison: the minimum-cost baseline has mean cost 23.8046 and makespan 534.16, while the minimum-time baseline has mean cost 32.2440 and makespan 38.615. GA and MA produce intermediate schedules.

| Tasks | GA fitness | MA fitness | GA makespan | MA makespan | GA cost | MA cost | MA-GA pHolm (fitness) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1.0945 | 1.0811 | 8.9006 | 8.6114 | 6.7181 | 6.7503 | 1.0000 |
| 50 | 1.1211 | 1.1040 | 20.1738 | 19.5783 | 16.8104 | 16.7322 | 0.0586 |
| 100 | 1.1397 | 1.1315 | 39.4424 | 38.6761 | 33.8143 | 33.9177 | 1.0000 |
| 200 | 1.1573 | 1.1612 | 80.0027 | 79.9883 | 68.5872 | 69.0144 | 1.0000 |

At `α = 0.5`, MA has a lower mean fitness for three of the four task counts, but none of the four paired GA/MA fitness differences remains significant after Holm correction across the 12 task-count × `α` scopes (`n = 10` matched seeds per task count). The result supports a small descriptive advantage, not a general claim that MA reliably beats GA under equal evaluation budgets. The equal-evaluation runtime was lower for MA at each task size after correction, but runtime reflects these implementations and this computer as well as the search method. All 480 equal-evaluation GA/MA/baseline records had zero unallocated tasks.

In the supporting equal-runtime study, MA had lower mean fitness than GA at `α = 0.5` for all four task sizes. The paired difference remained significant after Holm correction for 20, 50, and 100 tasks (adjusted `p = 0.0234`, `0.0234`, and `0.0391`); it was not significant for 200 tasks (`p = 0.2109`). The run-time limits were 0.14, 0.30, 0.60, and 1.05 seconds for 20, 50, 100, and 200 tasks. Treat this as supporting evidence because wall-clock budgets depend on the host and algorithm implementation.

Figure 1 compares GA and MA mean fitness for both evaluation budgets. Figures 2 and 3 show each algorithm's mean best-so-far fitness against candidate evaluations, with the shaded band showing the across-seed variation.

![Figure 1. GA and MA fitness under equal-evaluation and equal-runtime budgets.](../results/plots/ga_vs_ma.png)

![Figure 2. GA convergence by workload size at alpha 0.5.](../results/plots/ga_convergence.png)

![Figure 3. MA convergence by workload size at alpha 0.5.](../results/plots/ma_convergence.png)

More detailed means, standard deviations, medians, and paired tests are in `results/statistical_summary.csv` and `results/wilcoxon_tests.csv`.

### Parameter effects

The one-factor-at-a-time parameter study contains 480 runs: 48 tested settings × ten workload/seed pairs (50 and 100 tasks × five seeds), with `α = 0.5` and a 4,000-evaluation limit. The tables give mean fitness for each tested level; lower is better. The separate [GA parameter plots](../results/plots/ga_parameter_effects.png) and [MA parameter plots](../results/plots/ma_parameter_effects.png) show the same means with one standard deviation across the ten samples.

| GA factor | Mean fitness by tested level |
|---|---|
| Population size | 20: 1.1340 · 40: 1.1280 · 60: 1.1319 |
| Parent selection | Tournament: 1.1280 · rank: 1.1431 · roulette: 1.1547 |
| Tournament size | 2: 1.1365 · 3: 1.1280 · 5: 1.1274 |
| Crossover | Uniform: 1.1280 · one-point: 1.1315 · two-point: 1.1295 |
| Mutation type | Random reassignment: 1.1280 · swap: 1.1252 |
| Mutation rate | 0.01: 1.1393 · 0.02: 1.1280 · 0.05: 1.1517 |
| Survivor selection | Generational: 1.1280 · μ+λ: 1.1333 |
| Elitism | 0: 1.1377 · 2: 1.1280 · 5: 1.1269 |

| MA factor | Mean fitness by tested level |
|---|---|
| Population size | 20: 1.1140 · 40: 1.1243 · 60: 1.1251 |
| Parent selection | Tournament: 1.1243 · rank: 1.1208 · roulette: 1.1296 |
| Crossover | Uniform: 1.1243 · one-point: 1.1201 · two-point: 1.1210 |
| Mutation type | Random reassignment: 1.1243 · swap: 1.1154 |
| Mutation rate | 0.01: 1.1178 · 0.02: 1.1243 · 0.05: 1.1233 |
| Survivor selection | Generational: 1.1243 · μ+λ: 1.1232 |
| Elitism | 0: 1.1255 · 2: 1.1243 · 5: 1.1236 |
| Local-search rate | 0: 1.1280 · 0.05: 1.1230 · 0.10: 1.1243 · 0.20: 1.1160 |
| Local-search steps | 1: 1.1236 · 3: 1.1243 · 5: 1.1162 |

For GA, tournament selection and the default 0.02 mutation rate were competitive in this sample; roulette selection and a 0.05 mutation rate had higher mean fitness. For MA, swap mutation and the smaller population performed better in the fixed evaluation budget, and increasing local search to a 0.20 rate or five steps gave the lowest means among the tested levels. Crossover, survivor replacement, and elitism produced smaller differences. These are descriptive one-factor results: error bars are broad, configurations were not optimized jointly, and the best tested setting is not guaranteed to generalize.

![Figure 4. GA parameter effects on mean fitness at alpha 0.5.](../results/plots/ga_parameter_effects.png)

![Figure 5. MA parameter effects on mean fitness at alpha 0.5.](../results/plots/ma_parameter_effects.png)

### Baselines and system metrics

The minimum-cost and minimum-time schedules show the trade-off between objectives; neither dominates on both makespan and cost. GA and MA provide intermediate schedules, and their relative cost and makespan vary by workload size. Average CPU and RAM utilization at `α = 0.5` across the equal-evaluation experiment was 75.57% and 66.08% for GA, and 76.86% and 66.92% for MA. The saved results show zero unallocated tasks across the generated workloads. Runtime, utilization, completion-time, and waiting-time details for each method and workload are included in the CSV summary.

## 10. Implementation and development platform

The implementation uses Python 3.10 or later. NumPy, pandas, Matplotlib, and SciPy support data handling, plotting, and statistical analysis; Tkinter supplies the desktop interface. Install the dependencies with `python -m pip install -r requirements.txt`, launch the GUI with `python gui.py`, and run the experiment modules from the project directory. `README.md` lists the commands and output locations.

The GUI accepts workload and algorithm settings, validates numeric ranges, runs GA and MA away from the UI thread, and displays the metric table, convergence chart, and selected allocation. This keeps the controls responsive while an experiment is running. During review, the local-search swap evaluator was corrected to preserve the simulator's task-index execution order; the included main results, parameter sweep, and plots were all regenerated after that fix.

## 11. Team roles

The cover sheet has space for the six Mainstream team members, ordered by student ID, with Arabic names and handwritten attendance signatures. Fill the contribution column with the work each member actually completed.

| Member | ID and Arabic name | Actual contribution to confirm |
|---|---|---|
| 1 |  |  |
| 2 |  |  |
| 3 |  |  |
| 4 |  |  |
| 5 |  |  |
| 6 |  |  |

## 12. Limitations and future work

The simulator is intentionally small and static. A follow-up study could use a public workload trace; model arrivals, deadlines, dependencies, energy, and networking; compare dynamic provisioning; test larger and more diverse server pools; and use repeated or factorial parameter designs. A richer workload model could also compare mean completion time, tail latency, and cost under uncertainty. The current weighted objective compresses cost and makespan into one score; a Pareto-front analysis would show the full tradeoff between them.

Before course submission, the team should verify every figure and source, complete the member names and signatures on the cover sheet, select Project 24, and ensure each member can explain and defend the code, assumptions, and results.

## References

1. X. Chen, Y.-S. Ong, M.-H. Lim, and K. C. Tan, “A Multi-Facet Survey on Memetic Computation,” *IEEE Transactions on Evolutionary Computation*, vol. 15, no. 5, pp. 591–607, 2011. [doi:10.1109/TEVC.2011.2132725](https://doi.org/10.1109/TEVC.2011.2132725).
2. R. N. Calheiros, R. Ranjan, A. Beloglazov, C. A. F. De Rose, and R. Buyya, “CloudSim: A Toolkit for Modeling and Simulation of Cloud Computing Environments and Evaluation of Resource Provisioning Algorithms,” *Software: Practice and Experience*, vol. 41, no. 1, pp. 23–50, 2011. [doi:10.1002/spe.995](https://doi.org/10.1002/spe.995).
3. P. Pirozmand, A. A. Rahmani Hosseinabadi, M. Farrokhzad, M. Sadeghilalimi, S. Mirkamali, et al., “Multi-objective hybrid genetic algorithm for task scheduling problem in cloud computing,” *Neural Computing and Applications*, vol. 33, pp. 13075–13088, 2021. [doi:10.1007/s00521-021-06002-w](https://doi.org/10.1007/s00521-021-06002-w).
4. Z. Peng, P. Pirozmand, M. Motevalli, and A. Esmaeili, “Genetic Algorithm-Based Task Scheduling in Cloud Computing Using MapReduce Framework,” *Mathematical Problems in Engineering*, 2022, Article 4290382. [doi:10.1155/2022/4290382](https://doi.org/10.1155/2022/4290382).
5. M. Hussain, L.-F. Wei, A. Rehman, M. Ali, S. M. Waqas, and F. Abbas, “Cost-aware quantum-inspired genetic algorithm for workflow scheduling in hybrid clouds,” *Journal of Parallel and Distributed Computing*, vol. 191, Article 104920, 2024. [doi:10.1016/j.jpdc.2024.104920](https://doi.org/10.1016/j.jpdc.2024.104920).
6. J. P. Dehury, D. Kumar, and S. Kumar, “Joint optimization of resource utilization and makespan in cloud computing using genetic algorithm,” *Discover Computing*, vol. 29, Article 315, 2026. [doi:10.1007/s10791-026-10167-0](https://doi.org/10.1007/s10791-026-10167-0).

### Product documentation

7. Amazon Web Services, “What is Amazon EC2 Auto Scaling?” [AWS EC2 Auto Scaling User Guide](https://docs.aws.amazon.com/autoscaling/ec2/userguide/).
8. Kubernetes, “Kubernetes Scheduler.” [Kubernetes documentation](https://kubernetes.io/docs/concepts/scheduling-eviction/kube-scheduler/).
