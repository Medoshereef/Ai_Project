# Project 24 — Updated Rubric & Submission Traceability

**Course:** AI310 / CS361 — Artificial Intelligence, Fall 2026  
**Team:** 61  
**Project:** Cloud Resource Allocation using a Genetic Algorithm (GA) and a Memetic Algorithm (MA)

This document maps the official cover-sheet assessment items and the latest project-report instructions to the files that actually exist in this repository. It is a preparation and evidence checklist, **not a prediction or guarantee of marks**. The final mark depends on the instructor's assessment and each student's ability to explain and defend the implementation.

---

## 1. Official cover-sheet rubric (35 marks)

| Official criterion | Marks | Evidence in the current project | Final preparation / verification |
|---|---:|---|---|
| Report: Problem Definition, Literature Review, References, and Relevant Diagrams | 3 | `docs/Cloud_Resource_Allocation_Report_Team61.pdf`; research notes in `docs/papers_reasearch.md`; diagrams in `docs/flowcharts/` | Verify that the final PDF contains the actual problem definition, related work, citations and reference list, system design, and diagrams. Check every paper's bibliographic details/DOI and ensure in-text citations match the reference list. The team has six members; the announcement asks for 4–6 research papers according to team size, so retain at least six relevant papers if they are genuine and correctly cited. |
| Design of the Encoding and Fitness Function | 5 | `environment/simulator.py` (`fitness`, `validate_allocation`, `simulate`); `algorithms/operators.py` (`random_individual`, `repair`); `environment/tasks.py`; `environment/servers.py`; report PDF | Be able to explain that each chromosome is an allocation list, where gene `i` identifies the server assigned to task `i` and `-1` represents an unallocated task. Explain CPU/RAM feasibility, repair, makespan, cost, greedy-baseline normalization, the alpha weight, and the penalty for unallocated tasks. Verify the equations and variable names against the code. |
| Design of the Local Search | 5 | `algorithms/local_search.py` (`hill_climb`, `_incremental_hill_climb`); `algorithms/ma.py` (`run_ma`); `docs/flowcharts/local search.drawio.pdf`; report PDF | Explain the neighborhood moves (single-task reassignment and task swaps), feasibility handling, candidate/evaluation limits, the acceptance rule, and how alpha guides the search. Explain exactly when and how often MA applies local search. |
| Application of both GA and MA, including separate performance plots across generations | 7 | `algorithms/ga.py` (`run_ga`); `algorithms/ma.py` (`run_ma`); `results/convergence_history.csv`; `results/plots/ga_convergence.png`; `results/plots/ma_convergence.png`; `results/plots/convergence_curves.png`; `docs/flowcharts/GA.drawio.pdf`; `docs/flowcharts/MA.drawio.pdf` | Keep separate GA and MA convergence plots in the report. Explain the x-axis and y-axis and whether convergence is plotted by generation or evaluation count. For fair comparisons, state the experiment budget and settings. Do not describe the GUI's fixed-generation run as an equal-evaluation-budget experiment. |
| Discussion and analysis of parent selection, crossover, mutation, population sizes, local search, survivor selection, and elitism | 7 | `experiments/parameter_sweep.py`; `results/parameter_sweep.csv`; `results/plots/ga_parameter_effects.png`; `results/plots/ma_parameter_effects.png`; `experiments/statistical_analysis.py`; `results/statistical_summary.csv`; `results/wilcoxon_tests.csv`; report PDF | Discuss each factor requested on the cover sheet, not only the best configuration. State the parameter-sweep setup accurately: 50 and 100 tasks, five matched seeds, alpha = 0.5, and 4,000 evaluations. Treat these five-seed parameter-sweep outcomes as evidence with limited sample size; distinguish descriptive trends from statistically decisive conclusions. Explain Wilcoxon paired tests and Holm correction only to the extent actually performed. |
| Implementation | 8 | `app.py`; `main.py`; `algorithms/`; `environment/`; `baselines/`; `experiments/`; `analysis/`; `tests/` | Run the application and terminal demo on the presentation/submission machine. Run `python -m pytest`. Be ready to explain the simulator, GA/MA pipeline, operators, baselines, experiment runner, and generated outputs. Do not refer to a nonexistent `gui.py`; the current GUI entry point is `app.py` and it uses Streamlit. |

**Additional cover-sheet rules:** the cover sheet states that applying another algorithm incurs a 5-mark deduction; the two greedy methods in this project are comparison baselines, not additional evolutionary/local-search optimizers. The cover sheet also warns of a 70%–100% deduction from an individual student's grade if that student did not participate. Each member should therefore understand and be able to defend their contribution.

### GUI deduction (up to 3 marks)

| Official condition | Current evidence | Required check |
|---|---|---|
| Deduct 3 marks if there is no proper design for inputs or outputs | `app.py` implements the Streamlit interface | Launch with `streamlit run app.py`. Verify that users can set workload/seed/alpha and algorithm parameters, choose algorithms, view comparison metrics, allocations, convergence and resource details, and download the comparison table as CSV. Test readability and layout on the actual presentation screen. |

---

## 2. Latest project-report instructions: content checklist

| Required report section | Project evidence / location | What the final report must make clear |
|---|---|---|
| 1. Introduction and Project Overview | `docs/Cloud_Resource_Allocation_Report_Team61.pdf`; `README.md` | Problem, motivation, objectives, main functionalities, and similar applications with similarities/differences. Avoid presenting CloudSim, EC2 Auto Scaling, or Kubernetes as direct equivalents unless the comparison is carefully qualified. |
| 2. Literature Review | `docs/papers_reasearch.md`; report PDF | Review 4–6 relevant research papers for this six-member team. For each: summarize the problem, method, finding/contribution, and relevance to this project. A list of links alone is insufficient. Verify all references. |
| 3. Proposed Solution and System Design | `environment/`; `baselines/`; `docs/flowcharts/Block_Diagram.png`; report PDF | Explain inputs/outputs, task and server representation, allocation chromosome, constraints, simulator behavior, system components, and synthetic workload generation. State explicitly that this project uses generated synthetic workloads rather than a training dataset. |
| 4. Implemented AI Algorithms | `algorithms/ga.py`; `algorithms/ma.py`; `algorithms/operators.py`; `algorithms/local_search.py`; report PDF | Explain the actual implemented selection, crossover, mutation, repair, survivor selection, elitism, MA local search, termination/evaluation limits, and parameter choices. Distinguish general algorithm theory from this project's implementation. |
| 5. Experiments and Results | `experiments/run_experiments.py`; `experiments/parameter_sweep.py`; `results/*.csv`; `results/plots/`; report PDF | Report test instances, settings, separate algorithm results, runtime, makespan/cost/fitness and other relevant metrics, plots, and fair comparison conditions. The main comparison uses task counts 20/50/100/200, seeds 0–9, alpha in {0, 0.5, 1}, and 6,000 candidate evaluations per GA/MA run. The supporting equal-runtime comparison must be identified separately. |
| 6. Analysis and Discussion | `experiments/statistical_analysis.py`; `results/statistical_summary.csv`; `results/wilcoxon_tests.csv`; parameter-effect plots; report PDF | Interpret why results differ, how parameters and alpha affect outcomes, strengths/limitations, difficult cases, and the limits of the experimental evidence. Do not merely restate tables. |
| 7. Conclusion and Future Work | Report PDF | Summarize findings, achievement of objectives, limitations, and realistic future extensions. The simulator is synthetic/static and does not currently model such factors as task dependencies, network transfer, energy, failures, deadlines, or dynamic arrivals. |
| 8. References | Report PDF; `docs/papers_reasearch.md` | Use a consistent citation style; include complete and verifiable bibliographic details; make sure every cited work appears in the reference list and vice versa. |

---

## 3. Diagrams and visual evidence

| Diagram / visual | Current file | Purpose / check |
|---|---|---|
| System Block Diagram | `docs/flowcharts/Block_Diagram.png` | Show the real project pipeline from workload/input configuration through optimization, simulation/validation, and displayed results. |
| GA Flowchart | `docs/flowcharts/GA.drawio.pdf` | Match the implemented GA sequence: initialization, evaluation, parent selection, crossover, mutation, repair, survivor handling/elitism, and termination. |
| MA Flowchart | `docs/flowcharts/MA.drawio.pdf` | Show the GA-like evolutionary process plus the actual local-search stage and its application condition. |
| Fitness Flowchart | `docs/flowcharts/Fitness_FlowChart.drawio (1).svg` | Match the objective calculation, normalization, feasibility handling, and unallocated-task penalty in `environment/simulator.py`. |
| Simulation Flowchart | `docs/flowcharts/SimulateMetrics_FlowChart.drawio.svg` | Match the simulator's task scheduling, resource capacity checks, queue behavior, makespan and cost calculations. |
| Local Search Flowchart | `docs/flowcharts/local search.drawio.pdf` | Match the implemented neighborhood moves, candidate limits, feasibility checks, and strict-improvement behavior. |
| Analysis Flowchart | `docs/flowcharts/analysis.drawio.pdf` | Explain the analysis pipeline only to the extent it matches the experiment/statistics scripts. |
| Use-Case Diagram | `docs/flowcharts/use case.drawio.png` | Include if useful for explaining user-facing functions. |
| Class Diagram | `docs/flowcharts/class_diagram_final.drawio.svg` | Include if it accurately represents the actual classes and relationships. |
| Sequence Diagrams | `docs/flowcharts/ga_seq.drawio.pdf`; `docs/flowcharts/ma_seq.drawio.pdf`; `docs/flowcharts/gui.drawio.pdf` | Optional supporting UML; retain only if they clarify real interactions and match the code. |
| Results plots | `results/plots/*.png` | Plots complement, but do not replace, algorithm flowcharts. Explain axes, units, aggregation, and experiment settings in captions/text. |

The latest announcement requires Block Diagrams and algorithm Flowcharts. UML is conditional, not mandatory. Do not add diagrams merely to increase their number; correctness and consistency with the implementation matter more.

---

## 4. Reproducibility and testing checklist

Run these commands from the `cloud-resource-allocation` repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest
python -m experiments.run_experiments
python -m experiments.parameter_sweep
python -m experiments.statistical_analysis
python -m analysis.plots
streamlit run app.py
```

Notes:

- The experiment scripts overwrite generated files under `results/`; preserve a copy of final approved results before rerunning.
- Main GA/MA performance experiments: 20, 50, 100, and 200 tasks; seeds 0–9; alpha = 0, 0.5, 1; 6,000 candidate evaluations per run.
- Parameter sweep: 50 and 100 tasks; five matched seeds; alpha = 0.5; 4,000 evaluations.
- The Streamlit GUI uses a fixed-generation interactive run and does **not** expose the same evaluation-budget setting. GUI outputs should not be presented as if they were the equal-budget benchmark results.
- Runtime is machine-dependent. Record the machine/software environment if reporting wall-clock values.

---

## 5. Submission and presentation checklist

- [ ] Print the official cover sheet and bring it to the discussion, as instructed.
- [ ] Confirm Project 24 (Cloud Resource Allocation) is selected.
- [ ] Check all six members' IDs and Arabic names, ordered by ID, on the cover sheet.
- [ ] Complete the required handwritten attendance signatures on the discussion day.
- [ ] Include all members' names, IDs, level, department/section, and contribution descriptions in the documentation if required by the latest announcement/template.
- [ ] Upload **both** the final documentation PDF and the complete project code to the designated submission form no later than the discussion day.
- [ ] Do not treat a shared-folder link as a replacement for uploading the report and code to the form.
- [ ] Test the Streamlit GUI and terminal demo on the presentation computer.
- [ ] Ensure every team member can explain the problem, encoding, fitness, GA, MA/local search, experiments, results, and their own contribution.
- [ ] Ensure the final report and all diagrams describe the current code, not an earlier version.

---

## 6. Repository path corrections reflected in this version

The previous rubric map referenced `final_report.md` and `gui.py`, which are not the current report/application entry points in this repository. The correct current paths are:

- **Report:** `docs/Cloud_Resource_Allocation_Report_Team61.pdf`
- **GUI:** `app.py` (Streamlit)
- **Terminal demo:** `main.py`
- **Diagrams:** `docs/flowcharts/`
- **Experiments and outputs:** `experiments/` and `results/`

Use these paths when preparing the final submission and presentation.
