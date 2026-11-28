"""Entry point / quick demo."""
from environment import generate_tasks, get_servers, simulate
from baselines.heuristics import run_all_baselines
from algorithms.ga import GAConfig, run_ga
from algorithms.ma import MAConfig, run_ma

if __name__ == "__main__":
    tasks, servers = generate_tasks(10, seed=42), get_servers()
    print(f"{len(tasks)} tasks, {len(servers)} servers\n")

    baselines = run_all_baselines(tasks, servers, seed=0)
    time_ref = max(simulate(tasks, servers, baselines["min_time"]["best_allocation"])["makespan"], 1e-9)
    cost_ref = max(simulate(tasks, servers, baselines["min_cost"]["best_allocation"])["total_cost"], 1e-9)

    results = run_all_baselines(tasks, servers, time_ref=time_ref, cost_ref=cost_ref, alpha=0.5, seed=0)
    results["GA"] = run_ga(tasks, servers, GAConfig(alpha=0.5, seed=0), time_ref, cost_ref)
    results["MA"] = run_ma(tasks, servers, MAConfig(alpha=0.5, seed=0), time_ref, cost_ref)

    for name, r in results.items():
        sim = simulate(tasks, servers, r["best_allocation"])
        print(f"{name:12s} makespan={sim['makespan']:.2f}  cost={sim['total_cost']:.4f}  "
            f"unallocated={sim['unallocated']}  fitness={r['best_fitness']:.3f}  "
            f"runtime={r['runtime']:.6f}s")