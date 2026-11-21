"""Entry point / quick demo."""
from environment import generate_tasks, get_servers, simulate
from baselines.heuristics import run_all_baselines

if __name__ == "__main__":
    tasks, servers = generate_tasks(10, seed=42), get_servers()
    print(f"{len(tasks)} tasks, {len(servers)} servers\n")

    results = run_all_baselines(tasks, servers, seed=0)

    for name, r in results.items():
        sim = simulate(tasks, servers, r["best_allocation"])
        print(f"{name:12s} makespan={sim['makespan']:.2f}  cost={sim['total_cost']:.4f}  "
              f"unallocated={sim['unallocated']}  fitness={r['best_fitness']:.3f}  "
              f"runtime={r['runtime']:.6f}s")

    # TODO: call run_ga / run_ma and print results