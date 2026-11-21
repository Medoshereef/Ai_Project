"""Baselines the GA/MA must beat. Each returns an allocation list[int]."""
import random

from environment import get_feasible_servers, execution_time, execution_cost


def _build(tasks, servers, choose):
    """Shared loop: go through tasks in order, track reserved CPU/RAM per server,
    and let `choose(task, feasible, busy)` pick a server index from the feasible ones.
    If no server can fit the task, it stays unallocated (-1)."""
    used_cpu = [0] * len(servers)
    used_ram = [0.0] * len(servers)
    busy = [0.0] * len(servers)          # running busy time per server
    allocation = []
    for task in tasks:
        feasible = get_feasible_servers(task, servers, used_cpu, used_ram)
        if not feasible:
            allocation.append(-1)
            continue
        i = choose(task, feasible, busy)
        allocation.append(i)
        used_cpu[i] += task.cpu_required
        used_ram[i] += task.ram_required
        busy[i] += execution_time(task, servers[i])
    return allocation


def random_allocation(tasks, servers, seed=None):
    rng = random.Random(seed)
    return _build(tasks, servers, lambda task, feasible, busy: rng.choice(feasible))


def round_robin(tasks, servers):
    n = len(servers)
    state = {"next": 0}                  # server we want to try next

    def choose(task, feasible, busy):
        for step in range(n):            # first feasible server starting from the pointer
            i = (state["next"] + step) % n
            if i in feasible:
                state["next"] = (i + 1) % n
                return i

    return _build(tasks, servers, choose)


def first_fit(tasks, servers):
    return _build(tasks, servers, lambda task, feasible, busy: feasible[0])


def greedy_min_cost(tasks, servers):
    return _build(tasks, servers,
                  lambda task, feasible, busy: min(
                      feasible, key=lambda i: (execution_cost(task, servers[i]), i)))


def greedy_min_time(tasks, servers):
    # earliest finish time = server's current busy time + this task's duration
    return _build(tasks, servers,
                  lambda task, feasible, busy: min(
                      feasible, key=lambda i: (busy[i] + execution_time(task, servers[i]), i)))


def run_all_baselines(tasks, servers, time_ref=1.0, cost_ref=1.0, alpha=0.5, seed=None) -> dict:
    """Run every baseline. Returns {name: {'best_allocation','best_fitness','history','runtime'}}
    (same format as run_ga / run_ma so the results are directly comparable)."""
    import time
    from environment import fitness

    runners = {
        "random":      lambda: random_allocation(tasks, servers, seed),
        "round_robin": lambda: round_robin(tasks, servers),
        "first_fit":   lambda: first_fit(tasks, servers),
        "min_cost":    lambda: greedy_min_cost(tasks, servers),
        "min_time":    lambda: greedy_min_time(tasks, servers),
    }
    results = {}
    for name, run in runners.items():
        start = time.perf_counter()
        alloc = run()
        runtime = time.perf_counter() - start
        fit = fitness(tasks, servers, alloc, time_ref, cost_ref, alpha)
        results[name] = {"best_allocation": alloc, "best_fitness": fit,
                         "history": [fit], "runtime": runtime}
    return results