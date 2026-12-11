# Assessment Traceability

This map connects the attached Project 24 cover-sheet rubric to the project artifacts. It is a preparation checklist, not a promised grade; final marks depend on the instructor's review and the team's ability to explain and defend the work.

| Cover-sheet criterion | Evidence in this project | Team action before submission |
|---|---|---|
| Report, problem definition, literature review, references, diagrams — 3 | `final_report.md` contains the problem model, related work, references, workflow diagrams, experiments, and limitations. | Check every cited source and adapt the explanation to the team's own understanding. |
| State encoding and fitness — 5 | `environment/simulator.py`, `algorithms/operators.py`, and the encoding/objective sections of `final_report.md`. | Be ready to explain the gene representation, resource-feasibility rule, normalization, and unallocated-task penalty. |
| Local-search design — 5 | `algorithms/local_search.py` and the MA section of `final_report.md`. | Explain the one-task move and task-swap neighborhood, candidate limit, and strict-improvement rule. |
| GA and MA with separate performance plots — 7 | `algorithms/ga.py`, `algorithms/ma.py`, and `results/plots/ga_convergence.png` / `ma_convergence.png`. | Reproduce the figures and explain the common evaluation budget and convergence axis. |
| Analysis of selection, crossover, mutation, population, local search, survivors, and elitism — 7 | `experiments/parameter_sweep.py`, `results/parameter_sweep.csv`, and the report's parameter-study section and figures. | Review the five-seed sample and state which differences are descriptive rather than statistically decisive. |
| Implementation — 8 | `environment/`, `algorithms/`, `baselines/`, `experiments/`, `analysis/`, and `gui.py`. | Run the app on the submission machine, capture a demo if required, and be prepared to discuss the code. |
| GUI input/output deduction — up to 3 marks | `gui.py` offers editable inputs, validation, a metrics table, a convergence chart, allocation output, and CSV export. | Launch it on the presentation computer and confirm the display scale, fonts, and Tk support. |
| Project selection and team information on cover sheet | Attached cover template includes a checkbox for Project 24 and roster/signature fields. | Tick Cloud Resource Allocation; type members' IDs and Arabic names in ID order; obtain the required handwritten attendance signatures. |

The greedy schedules are comparison baselines for the required GA/MA evaluation. They are not additional evolutionary or local-search optimizers.
