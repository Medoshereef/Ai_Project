# 2. Literature Review

## 2.1 Scope and Selection of Papers

Our project allocates independent tasks to heterogeneous cloud servers under CPU and RAM constraints. The goal is to minimize a weighted combination of makespan and monetary cost using a Genetic Algorithm (GA) and a Memetic Algorithm (MA), and to compare both against greedy baselines.

We reviewed six freely accessible papers that cover three themes:

1. **GA-based scheduling in the cloud** (papers [1], [2], [3]).
2. **Memetic algorithms, i.e. GA combined with local search** (papers [4], [5]).
3. **A survey of hybrid metaheuristics and the metrics used to evaluate them** (paper [6]).

For each paper we state its topic, the method it uses, the results it reports, and how it relates to our work.

**Our approach in brief (used as the reference point for the comparisons below).** A solution is an integer list in which gene *i* is the server assigned to task *i*. The objective is `fitness = α·makespan/time_ref + (1−α)·cost/cost_ref + penalty`. The GA offers tournament, roulette and rank selection; uniform, one-point and two-point crossover; and random-reassignment or swap mutation. The MA adds hill climbing (one-task server moves and task swaps) on a fraction of the offspring and keeps a change only if it improves the objective. The baselines are a minimum-cost and a minimum-time greedy schedule.

---

## 2.2 Review of Selected Papers

### [1] A parallel multi-objective genetic algorithm for scheduling scientific workflows in cloud computing

*Sardaraz and Tahir, International Journal of Distributed Sensor Networks, 2020 (open access).*

- **Topic.** Scheduling scientific workflows on cloud resources, which is an NP-hard problem. The paper optimizes makespan, monetary cost and load balance at the same time.
- **Method.** A multi-objective GA. The algorithm first finds the best solution for each individual objective and then uses these to derive a solution that balances all of them. The paper also describes a parallel design.
- **Reported results.** The algorithm is evaluated on benchmark datasets and compared with a standard GA, particle swarm optimization (PSO) and a specialized scheduler. The authors report better makespan and lower cost, with a well-balanced load.
- **Relevance to our project.** Like us, the paper treats time and cost as competing objectives and uses a GA as the search engine. Its idea of first solving each objective alone has a counterpart in our weighted objective: α = 1 targets time only, α = 0 targets cost only, and α = 0.5 balances both. Its comparison against a standard GA and PSO supports our choice to benchmark an improved algorithm (the MA) against the plain GA. The main difference is that it handles workflows with task dependencies, which our model does not include.

### [2] A GA based approach for task scheduling in multi-cloud environment

*Tejaswi, Azharuddin and Jana, arXiv:1511.08707 (preprint).*

- **Topic.** Minimizing makespan when scheduling dependent tasks (DAG workflows) across several clouds with heterogeneous resources.
- **Method.** A GA with a one-dimensional chromosome whose length equals the number of tasks. Each gene holds the index of the cloud assigned to that task. Fitness is derived from the expected-time-to-compute (ETC) matrix and the dependency relations. The GA uses roulette-wheel selection and one-point crossover. Its mutation is problem-aware: it takes a random task from the busiest cloud and moves it to the least utilized one, together with the tasks that depend on it.
- **Reported results.** Tests on the benchmark instances of Braun et al. (512×16 and 1024×32, twelve instance types) show the best makespan on the `u_i_lolo` instance and moderate results on `u_c_lohi` and `u_s_lohi`.
- **Relevance to our project.** The chromosome encoding is the same as ours (one gene per task holding the server index), which supports our representation. Its mutation moves work from the most loaded machine to the least loaded one. This shows the value of problem-aware operators, and our repair operator and the MA's local search pursue the same idea. Our GA is more configurable (three selection methods, three crossover types, two mutation types, two survivor strategies). The paper optimizes only makespan and has no cost objective or CPU/RAM capacity constraints.

### [3] Hybrid Job Scheduling Algorithm for Cloud Computing Environment

*Javanmardi, Shojafar, Amendola, Cordeschi, Liu and Abraham, arXiv:1404.5528, 2014 (the arXiv listing titles it "Hybrid Genetic Algorithm for Cloud Computing Applications").*

- **Topic.** Job scheduling in the cloud that reduces total execution time and execution cost while keeping the load balanced across resources.
- **Method.** A GA modified with fuzzy logic. A job is a gene, and a chromosome is a set of jobs mapped to resources. A fuzzy inference system computes fitness from job length and resource properties (CPU speed, RAM, bandwidth). Fuzzy rules also replace the usual one-point or two-point crossover. The aim is to match long jobs to powerful resources and to need fewer iterations.
- **Reported results.** On CloudSim (10 data centers, 50 VMs, 100–1000 jobs) the algorithm is compared with ACO and MACO on average makespan and degree of imbalance. The authors report roughly 50% lower execution time and 45% lower execution cost.
- **Relevance to our project.** The paper shows that making the GA aware of resource capacity (speed, RAM) improves results. This is what our heterogeneous server model (speed, CPU, RAM and price all rising with server size) and our feasibility-aware operators rely on. It also uses the same metric families we report: makespan, cost and a balance/utilization measure. Our hybridization uses local search instead of fuzzy logic, and our comparison set is GA, MA and greedy baselines rather than ACO variants.

### [4] Task Assignment in Distributed Systems based on PSO Approach

*Kashani, arXiv:2112.00053.*

- **Topic.** The static task assignment problem in distributed systems: assigning tasks to heterogeneous processors to minimize makespan and maximize CPU utilization. The problem is NP-complete.
- **Method.** A memetic algorithm in which PSO serves as the local search inside a GA. A chromosome lists the processor assigned to each task. Fitness combines makespan, communication cost, average CPU utilization and the number of acceptable processor queues, with adjustable weights.
- **Reported results.** Experiments vary the number of tasks, the population size and the number of generations. The memetic algorithm gives lower makespan and higher CPU utilization than the plain GA, and the author notes that the GA scales poorly.
- **Relevance to our project.** This is the closest match to our experimental question, because it directly compares a GA with a memetic version of the same GA. Its experiments (varying tasks, population size and generations) resemble our main comparison and our parameter study. Our work differs in the local search (hill climbing with one-task moves and swaps instead of PSO). We also compare under a fixed evaluation budget over ten seeds, and we apply paired Wilcoxon tests with Holm correction. In the sections we reviewed, the paper presents results as plots without statistical tests.

### [5] Workflow Scheduling in Cloud Computing Using Memetic Algorithm

*Alsmady, Al-Khraishi, Mardini, Alazzam and Khamayseh, IEEE JEEIT 2019, doi:10.1109/JEEIT.2019.8717430.*

- **Topic.** Cloud workflow scheduling that considers cost and deadline as two objectives for scientific workflows.
- **Method.** A memetic algorithm built on a GA, with hill climbing as an extra operator. The GA runs normally, then a selected group of individuals is improved by hill climbing. To keep the cost of local search low, the hill climbing is limited to at most ten steps per individual. An improved solution replaces the original, and otherwise the old solution is kept. The settings are population size 50, mutation rate 10% and 50 iterations.
- **Reported results.** In CloudSim, with workflows of 100 to 3000 tasks on 8 VMs, the MA is compared with a GA and PSO on makespan, cost and fitness. The three algorithms perform similarly on the small workflows, while the MA has the best fitness and reduces cost on the large ones.
- **Relevance to our project.** This is the model for our MA: GA plus hill climbing, local search applied to part of the population, a cap on local-search steps, and replacement only when the objective improves. Our configuration exposes the same controls (`local_search_rate` and `local_search_steps`) and studies their effect in the parameter sweep. Differences: we apply hill climbing to the best fraction of the offspring rather than to random individuals, and we compare GA and MA at an equal evaluation budget so the extra cost of local search is accounted for.
- **Access note.** The IEEE original is paywalled. A free copy is available on Academia.edu, which may ask for a free sign-in.

### [6] Task Scheduling in Cloud Computing Using Hybrid Meta-heuristic: A Review

*Patel and Singh, arXiv:2201.09242, 2022.*

- **Topic.** A survey of hybrid metaheuristics for cloud task scheduling. It covers GA, tabu search, harmony search, ABC, PSO, ACO, simulated annealing and their hybrids.
- **Method.** A structured literature review. It describes each base algorithm (for the GA: population, fitness, selection, crossover, mutation), then summarizes the hybrids, their metrics and their reported gains. It also has a section on performance metrics: makespan, throughput, response time, waiting time and total cost.
- **Main conclusions.** Hybrid algorithms generally outperform the same algorithms used alone. Makespan is the most common metric, and energy-based metrics are increasingly used. Most hybrids use basic versions of their component algorithms, and dynamic scheduling remains an open problem.
- **Relevance to our project.** It justifies the main premise of our work: combining a global evolutionary search with a local refinement step (the MA) is an established way to improve scheduling quality. Its description of GA selection methods (roulette wheel, tournament, rank) matches the options in our implementation. It also supports our choice of makespan and cost as the main metrics. Our model is static with independent tasks, so dynamic arrivals, which the survey lists as an open problem, are outside our scope.

---

## 2.3 Comparative Summary

| Ref | Problem model | Algorithm | Objectives / metrics | Compared against | Relation to our work |
|---|---|---|---|---|---|
| [1] | Scientific workflows | Parallel multi-objective GA | Makespan, cost, load balance | Standard GA, PSO, specialized scheduler | Same objectives (time and cost) with a GA |
| [2] | Dependent tasks, multi-cloud | GA with problem-aware mutation | Makespan | Benchmark instances (Braun et al.) | Same encoding (gene = resource index) |
| [3] | Cloud jobs, heterogeneous VMs | GA + fuzzy logic | Time, cost, degree of imbalance | ACO, MACO | Resource-aware assignment, metric choice |
| [4] | Static task assignment | GA + PSO local search (MA) | Makespan, CPU utilization | Plain GA | Direct GA vs MA comparison |
| [5] | Cloud workflows | GA + hill climbing (MA) | Makespan, cost, fitness | GA, PSO | Closest to our MA design |
| [6] | Survey | Hybrid metaheuristics | Makespan, cost, energy, others | n/a | Justifies hybridization and metrics |

## 2.4 Summary and Positioning of Our Work

The reviewed papers agree on three points that shape our project. First, cloud task scheduling is NP-hard, so metaheuristics such as GA are a standard approach. Second, hybridizing a GA with local search (memetic algorithms) tends to improve solution quality compared with the plain GA, as papers [4] and [5] report and survey [6] supports. Third, makespan and cost are the usual objectives, often joined by load balance or utilization.

Based on the papers we reviewed, several aspects are not covered together in any single one of them, and our project addresses them in one framework:

- **Multi-resource feasibility.** Each task has CPU and RAM demands, and every server has CPU and RAM limits, with tasks running concurrently while capacity allows.
- **A single normalized objective.** The α-weighted combination of makespan and cost, normalized by greedy reference schedules, lets us study the full range from cost-only to time-only.
- **Equal-budget comparison.** GA and MA are compared under the same number of fitness evaluations, together with the two greedy baselines.
- **Statistical validation.** Results are aggregated over ten seeds and tested with paired Wilcoxon tests and Holm correction.

---

## References

[1] M. Sardaraz and M. Tahir, "A parallel multi-objective genetic algorithm for scheduling scientific workflows in cloud computing," *International Journal of Distributed Sensor Networks*, vol. 16, no. 8, Aug. 2020, doi: 10.1177/1550147720949142. (Open access)

[2] T. T. Tejaswi, M. Azharuddin, and P. K. Jana, "A GA based approach for task scheduling in multi-cloud environment," arXiv:1511.08707. https://arxiv.org/abs/1511.08707

[3] S. Javanmardi, M. Shojafar, D. Amendola, N. Cordeschi, H. Liu, and A. Abraham, "Hybrid job scheduling algorithm for cloud computing environment," arXiv:1404.5528, 2014. https://arxiv.org/abs/1404.5528

[4] M. H. Kashani, "Task assignment in distributed systems based on PSO approach," arXiv:2112.00053. https://arxiv.org/abs/2112.00053

[5] A. Alsmady, T. Al-Khraishi, W. Mardini, H. Alazzam, and Y. Khamayseh, "Workflow scheduling in cloud computing using memetic algorithm," in *Proc. 2019 IEEE Jordan Int. Joint Conf. on Electrical Engineering and Information Technology (JEEIT)*, 2019, doi: 10.1109/JEEIT.2019.8717430. Free copy: https://www.academia.edu/41497231

[6] S. K. Patel and A. Singh, "Task scheduling in cloud computing using hybrid meta-heuristic: A review," arXiv:2201.09242, 2022. https://arxiv.org/abs/2201.09242