"""Streamlit dashboard for Cloud Resource Allocation using GA and MA."""
from pathlib import Path
import sys
import time

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import altair as alt

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from environment import generate_tasks, get_servers, simulate, fitness
from baselines.heuristics import run_all_baselines
from algorithms.ga import GAConfig, run_ga
from algorithms.ma import MAConfig, run_ma

st.set_page_config(page_title="Cloud Resource Allocator", page_icon="", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], [data-testid="stAppViewContainer"] {font-family:'Inter',sans-serif;}

div[data-testid="stStatusWidget"] {
    display: none !important;
}

.block-container {
            padding-top:2rem; 
            padding-bottom:3rem; 
            max-width:1500px;
            }
            
.hero {
            padding:1.8rem 2rem;
            border-radius:20px;
            background:linear-gradient(120deg,#101c3a,#174ea6 58%,#0f9b8e);
            color:white;
            margin-bottom:1.35rem;
            box-shadow:0 12px 32px rgba(16,28,58,.16);
            }
            
.hero h1 {
            font-size:2.15rem;
            margin:0 0 .45rem 0;
            font-weight:800;
            letter-spacing:-.04em;
            }

.hero p {
            margin:0;
            color:#e1edff;
            font-size:1rem;
            }

div[data-testid="stMetric"] {
            padding:16px;
            border:1px solid #e1eaf5;
            border-radius:16px;
            box-shadow:0 3px 12px rgba(20,50,90,.04);
            }

section[data-testid="stSidebar"] {
            border-right:1px solid #e7edf5;
            }

.stButton>button {
            border-radius:12px;
            font-weight:700;
            min-height:2.8rem;
            }

.stTabs [data-baseweb="tab"] {
            font-weight:600;
            }
</style>
            
<div class="hero">
    <h1>Cloud Resource Allocation</h1>
    <p>Intelligent task scheduling and resource optimization with Genetic Algorithm (GA), Memetic Algorithm (MA), and baseline heuristics.</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("## Experiment Settings")
num_tasks = st.sidebar.slider("Number of Tasks", 5, 200, 30, 5)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
alpha = st.sidebar.slider("Time–Cost Trade-off (α)", 0.0, 1.0, 0.5, 0.05,
                            help="0 = prioritize cost, 1 = prioritize execution time.")
algorithms = st.sidebar.multiselect(
    "Algorithms to Run",
    ["Min Cost", "Min Time", "GA", "MA"],
    default=["Min Cost", 
                "Min Time",
                "GA", 
                "MA"],
)
st.sidebar.markdown("---")
st.sidebar.markdown("### GA / MA Parameters")
population = st.sidebar.slider("Population Size", 10, 100, 30, 5)
generations = st.sidebar.slider("Number of Generations", 10, 500, 120, 10)
mutation = st.sidebar.slider("Mutation Rate", 0.0, 0.5, 0.05, 0.01)
crossover = st.sidebar.slider("Crossover Rate", 0.0, 1.0, 0.8, 0.05)

selection_method = st.sidebar.selectbox("Selection Method",
                                            ["Tournament", "Roulette", "Rank"], 
                                            index=0)
tournament_k = 3
if(selection_method == "Tournament"):
    tournament_k = st.sidebar.slider("Tournament Size (K)", 1, population, 3, 1)

crossover_method = st.sidebar.selectbox("Crossover Method", 
                                            ["Uniform", "One_point", "Two_point"],
                                            index=0)
mutation_method = st.sidebar.selectbox("Mutation Method",
                                            ["Random", "Swap"],
                                            index=0)

survivor_method = st.sidebar.selectbox("Survivor Method",
                                            ["Generational", "Plus"],
                                            index=0)
elitism = 2
if(survivor_method == "Generational"): 
    elitism = st.sidebar.slider("Elitism", 0, population, 2, 1)

local_rate = st.sidebar.slider("MA Local Search Rate", 0.0, 1.0, 0.2, 0.05)
local_steps = st.sidebar.slider("Local Search Steps", 0, 20, 5)

label_to_key = {
                    "Min Cost":"min_cost",
                    "Min Time":"min_time", 
                    "GA":"GA",
                    "MA":"MA",
                    "Tournament":"tournament",
                    "Roulette":"roulette",
                    "Rank":"rank",
                    "Uniform":"uniform",
                    "One_point":"one_point",
                    "Two_point":"two_point",
                    "Random":"random",
                    "Swap":"swap",
                    "Generational":"generational",
                    "Plus":"plus",
                }

def create_chart(df, metric, title):

    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("Task Count:O", title="Task Count"),
            xOffset="Algorithm:N",
            y=alt.Y(f"{metric}:Q", title="Utilization (%)"),
            color="Algorithm:N"
        )
        .properties(
            title=title,
            height=250
        )
    )

run = st.button("Run Experiment", type="primary", use_container_width=True)
if run:
    if not algorithms:
        st.warning("Please select at least one algorithm.")
    else:
        tasks = generate_tasks(int(num_tasks), seed=int(seed))
        servers = get_servers()
        progress = st.progress(0, text="Preparing tasks and servers...")
        status = st.empty()
        results = {}
        try:
            # Reference values normalize the two objective components, matching main.py.
            refs = run_all_baselines(tasks, servers)
            time_ref = max(simulate(tasks, servers, refs["min_time"]["best_allocation"])["makespan"], 1e-9)
            cost_ref = max(simulate(tasks, servers, refs["min_cost"]["best_allocation"])["total_cost"], 1e-9)
            selected_keys = [label_to_key[x] for x in algorithms]
            total = len(selected_keys)
            for idx, key in enumerate(selected_keys):
                status.info(f"Running: {key} ({idx+1}/{total})")
                if key in refs:
                    result = refs[key]
                    result["best_fitness"] = fitness(tasks, servers, result["best_allocation"], time_ref, cost_ref, alpha)
                    result["history"] = [result["best_fitness"]]
                elif key == "GA":
                    result = run_ga(tasks, servers, 
                                    GAConfig(
                                        population_size=population,
                                        generations=generations,
                                        crossover_rate=crossover,
                                        mutation_rate=mutation,
                                        tournament_k=tournament_k,
                                        elitism=elitism,
                                        alpha=alpha,
                                        seed=int(seed),
                                        selection_method=label_to_key[selection_method],
                                        crossover_method=label_to_key[crossover_method],
                                        mutation_method=label_to_key[mutation_method],
                                        survivor_method=label_to_key[survivor_method],
                                        ),
                                        time_ref, 
                                        cost_ref,
                                            )
                else:
                    result = run_ma(tasks, servers,
                                    MAConfig(
                                        population_size=population,
                                        generations=generations,
                                        crossover_rate=crossover,
                                        mutation_rate=mutation,
                                        tournament_k=tournament_k,
                                        elitism=elitism,
                                        selection_method=label_to_key[selection_method],
                                        crossover_method=label_to_key[crossover_method],
                                        mutation_method=label_to_key[mutation_method],
                                        survivor_method=label_to_key[survivor_method],
                                        alpha=alpha, 
                                        seed=int(seed), 
                                        local_search_rate=local_rate,
                                        local_search_steps=local_steps,
                                        )
                                    , time_ref, cost_ref)
                results[key] = result
                progress.progress((idx + 1) / total, text=f"Completed {key}")

            rows, schedules = [], {}
            for name, result in results.items():
                sim = simulate(tasks, servers, result["best_allocation"])
                schedules[name] = sim
                rows.append({
                    "Algorithm": name,
                    "Fitness": result["best_fitness"],
                    "Makespan (s)": sim["makespan"],
                    "Total Cost": sim["total_cost"],
                    "CPU Utilization (%)": sim["cpu_utilization"],
                    "RAM Utilization (%)": sim["ram_utilization"],
                    "Unallocated": sim["unallocated"],
                    "Runtime (s)": result["runtime"],
                    "Evaluations": result.get("evaluations", 1),
                })
            summary = pd.DataFrame(rows).sort_values("Fitness")
            st.session_state["experiment"] = {
                "tasks": tasks, "servers": servers, "results": results,
                "sims": schedules, "summary": summary,
            }

            #------------>Edit #1
            if "runtime_history" not in st.session_state:
                st.session_state["runtime_history"] = []

            for name, result in results.items():
                st.session_state["runtime_history"].append({
                    "Task Count": num_tasks,
                    "Algorithm": name,
                    "Runtime": result["runtime"]
                })

            sims = {
                    name: simulate(tasks, servers, result["best_allocation"])
                    for name, result in results.items()
                }
            
            if "utilization_history" not in st.session_state:
                st.session_state["utilization_history"] = []

            for name, sim in sims.items():
                st.session_state["utilization_history"].append({
                    "Task Count": num_tasks,
                    "Algorithm": name,
                    "CPU Utilization (%)": sim["cpu_utilization"],
                    "RAM Utilization (%)": sim["ram_utilization"]
                })

            status.success("Experiment completed successfully.")
        except Exception as exc:
            st.error(f"An error occurred while running the experiment: {exc}")
        finally:
            progress.empty()
            status.empty()

if "experiment" not in st.session_state:
    st.markdown("### Get Started")
    c1, c2, c3 = st.columns(3)
    c1.info("**1. Configure the experiment**\n\nSet the number of tasks and the α trade-off in the sidebar.")
    c2.info("**2. Select algorithms**\n\nCompare baseline heuristics with GA and MA.")
    c3.info("**3. Analyze results**\n\nExplore performance metrics, task assignments, and convergence.")
    st.caption("This dashboard uses the simulation environment and algorithms already implemented in the environment, algorithms, and baselines modules.")
else:
    data = st.session_state["experiment"]
    tasks, servers, results, sims, summary = data["tasks"], data["servers"], data["results"], data["sims"], data["summary"]
    st.markdown("## 📊 Performance Overview")
    best = summary.iloc[0]
    best_name = best["Algorithm"]
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Best Algorithm (Fitness)", best_name)
    m2.metric("Best Makespan", f"{summary['Makespan (s)'].min():.3f} s")
    m3.metric("Lowest Cost", f"{summary['Total Cost'].min():.4f}")
    m4.metric("Unallocated Tasks", int(best["Unallocated"]))

    tab1, tab2, tab3, tab4 = st.tabs(["Algorithm Comparison", "Task Allocation", "GA / MA Convergence", "Resource Details"])
    with tab1:
        st.markdown("### Results Comparison")
        st.dataframe(summary, use_container_width=True, hide_index=True,
                    column_config={"Fitness":st.column_config.NumberColumn(format="%.5f"),
                                    "Makespan (s)":st.column_config.NumberColumn(format="%.3f"),
                                    "Total Cost":st.column_config.NumberColumn(format="%.5f"),
                                    "Runtime (s)":st.column_config.NumberColumn(format="%.4f")})
        chart_df = summary.set_index("Algorithm")[["Makespan (s)", "Total Cost"]]

        
        st.markdown("### Execution Time & Cost")
        st.bar_chart(chart_df)

        st.download_button("Download Results (CSV)", summary.to_csv(index=False).encode("utf-8-sig"),
                                file_name="allocation_results.csv", mime="text/csv")
    with tab2:
        chosen = st.selectbox("View task allocation for", list(results.keys()))
        allocation = results[chosen]["best_allocation"]
        alloc_rows = []
        for task, server_idx in zip(tasks, allocation):

            alloc_rows.append({
                                "Task ID":task.task_id, 
                                "CPU Required":task.cpu_required,
                                "RAM Required":task.ram_required, 
                                "Workload":task.workload,
                                "Assigned Server":"Unallocated" if server_idx == -1 else f"Server {server_idx}"
                            })
            
        st.dataframe(pd.DataFrame(alloc_rows), use_container_width=True, hide_index=True)
        sched = pd.DataFrame(sims[chosen]["schedule"])
        if not sched.empty:
            st.markdown("### Execution Schedule")
            st.dataframe(sched, use_container_width=True, hide_index=True)
    with tab3:
        convergence = []
        ga_convergance = []
        ma_convergance = []

        for name in ["GA"]:
            if name in results:
                for gen, val in enumerate(results[name]["history"]):
                    ga_convergance.append({"Generation":gen, "Fitness":val, "Algorithm":name})

        for name in ["MA"]:
            if name in results:
                for gen, val in enumerate(results[name]["history"]):
                    ma_convergance.append({"Generation":gen, "Fitness":val, "Algorithm":name})

        for name in ["GA", "MA"]:
            if name in results:
                for gen, val in enumerate(results[name]["history"]):
                    convergence.append({"Generation":gen, "Fitness":val, "Algorithm":name})

        if ga_convergance or ma_convergance:

            if ga_convergance:
                st.markdown("GA Convergance")
                ga_df = pd.DataFrame(ga_convergance)
                st.line_chart(ga_df.pivot(index="Generation", columns="Algorithm", values="Fitness"))
            
            if ma_convergance:
                st.markdown("MA Convergance")
                ma_df = pd.DataFrame(ma_convergance)
                st.line_chart(ma_df.pivot(index="Generation", columns="Algorithm", values="Fitness"))

            if ga_convergance and ma_convergance:
                st.markdown("GA/MA Convergance")
                conv_df = pd.DataFrame(convergence)
                st.line_chart(conv_df.pivot(index="Generation", columns="Algorithm", values="Fitness"))

            st.caption("A lower fitness value indicates a better solution. Baseline heuristics do not produce a generation history.")
        else:
            st.info("Run GA or MA to display the convergence curve.")
    with tab4:
        chosen = st.selectbox("Algorithm", list(results.keys()), key="resource_alg")
        sim = sims[chosen]
        resource_rows = []
        for i, server in enumerate(servers):

            resource_rows.append({
                "Server":f"Server {server.server_id}",
                "CPU Capacity":server.cpu_capacity,
                "Peak CPU Used":sim["server_cpu_used"][i],
                "RAM Capacity":server.ram_capacity,
                "Peak RAM Used":sim["server_ram_used"][i],
                "Busy Time (s)":sim["server_busy_time"][i]
                })
            
        st.dataframe(pd.DataFrame(resource_rows), use_container_width=True, hide_index=True)
        util = pd.DataFrame(resource_rows).set_index("Server")[["Peak CPU Used", "Peak RAM Used"]]
        st.bar_chart(util)
        col1, col2 = st.columns(2)
        utilization_df = pd.DataFrame(st.session_state["utilization_history"])

        with col1:
            st.altair_chart(
                create_chart(
                    utilization_df,
                    "CPU Utilization (%)",
                    "Mean CPU Utilization (%)"
                ),
                use_container_width=True
            )

        with col2:
            st.altair_chart(
                create_chart(
                    utilization_df,
                    "RAM Utilization (%)",
                    "Mean RAM Utilization (%)"
                ),
                use_container_width=True
            )

st.markdown("---")