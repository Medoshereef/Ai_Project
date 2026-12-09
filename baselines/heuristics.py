"""Baselines the GA/MA must beat. Each returns an allocation list[int]."""
from heapq import heappop, heappush
import random
import time

from environment import (execution_cost, execution_time, fitness, get_feasible_servers,
                         simulate_server_metrics)


def _earliest_start(task, server, heap, used_cpu, used_ram, current_time):
    """Return the earliest start time for `task` on `server` without mutating state."""
    if used_cpu + task.cpu_required <= server.cpu_capacity and used_ram + task.ram_required <= server.ram_capacity:
        return current_time
    temp_cpu = used_cpu
    temp_ram = used_ram
    t = current_time
    for fin, c, r in sorted(heap):
        temp_cpu -= c
        temp_ram -= r
        if fin > t:
            t = fin
        if temp_cpu + task.cpu_required <= server.cpu_capacity and temp_ram + task.ram_required <= server.ram_capacity:
            return t
    return t


def _build(tasks, servers, choose, task_order=None):
    """Place tasks in `task_order` using a timeline state per server."""
    n_servers = len(servers)
    heaps: list[list[tuple[float, int, float]]] = [[] for _ in range(n_servers)]
    used_cpu = [0] * n_servers
    used_ram = [0.0] * n_servers
    now = [0.0] * n_servers
    server_makespan = [0.0] * n_servers
    allocation = [-1] * len(tasks)

    order = range(len(tasks)) if task_order is None else task_order
    for idx in order:
        task = tasks[idx]
        feasible = get_feasible_servers(task, servers)
        if not feasible:
            continue
        state = {
            "heaps": heaps,
            "used_cpu": used_cpu,
            "used_ram": used_ram,
            "now": now,
            "makespan": server_makespan,
        }
        s = choose(task, feasible, state)
        allocation[idx] = s

        server = servers[s]
        heap = heaps[s]
        t = now[s]
        while used_cpu[s] + task.cpu_required > server.cpu_capacity or used_ram[s] + task.ram_required > server.ram_capacity:
            fin, c, r = heappop(heap)
            used_cpu[s] -= c
            used_ram[s] -= r
            if fin > t:
                t = fin
            while heap and heap[0][0] <= t:
                _, c2, r2 = heappop(heap)
                used_cpu[s] -= c2
                used_ram[s] -= r2
        now[s] = t
        finish = t + execution_time(task, server)
        heappush(heap, (finish, task.cpu_required, task.ram_required))
        used_cpu[s] += task.cpu_required
        used_ram[s] += task.ram_required
        if finish > server_makespan[s]:
            server_makespan[s] = finish

    return allocation


def random_allocation(tasks, servers, seed=None):
    rng = random.Random(seed)
    return _build(tasks, servers, lambda task, feasible, state: rng.choice(feasible))


def round_robin(tasks, servers):
    n = len(servers)
    cursor = {"next": 0}

    def choose(task, feasible, state):
        feasible_set = set(feasible)
        for step in range(n):
            i = (cursor["next"] + step) % n
            if i in feasible_set:
                cursor["next"] = (i + 1) % n
                return i
        return feasible[0]

    return _build(tasks, servers, choose)


def greedy_min_cost(tasks, servers):
    return _build(
        tasks,
        servers,
        lambda task, feasible, state: min(
            feasible, key=lambda i: (execution_cost(task, servers[i]), i)
        ),
    )


def greedy_min_time(tasks, servers):
    def choose(task, feasible, state):
        return min(
            feasible,
            key=lambda i: (
                _earliest_start(
                    task,
                    servers[i],
                    state["heaps"][i],
                    state["used_cpu"][i],
                    state["used_ram"][i],
                    state["now"][i],
                )
                + execution_time(task, servers[i]),
                i,
            ),
        )

    return _build(tasks, servers, choose)


def least_loaded(tasks, servers):
    """LPT-style balanced greedy: largest-workload tasks first onto the least-loaded server.

    fitness()/simulate() always run a server's tasks in task-index order, so each
    candidate placement is scored by re-simulating that server's tasks in index
    order. The heuristic therefore optimises the same schedule that gets evaluated.
    """
    order = sorted(
        range(len(tasks)),
        key=lambda i: (tasks[i].workload, tasks[i].cpu_required, tasks[i].ram_required),
        reverse=True,
    )
    assigned = [[] for _ in servers]          # task indices per server, kept sorted
    allocation = [-1] * len(tasks)

    for idx in order:
        task = tasks[idx]
        feasible = get_feasible_servers(task, servers)
        if not feasible:
            continue

        def score(s):
            trial = sorted(assigned[s] + [idx])            # evaluator order
            makespan, _ = simulate_server_metrics([tasks[k] for k in trial], servers[s])
            return (makespan, execution_cost(task, servers[s]), s)

        best = min(feasible, key=score)
        assigned[best].append(idx)
        assigned[best].sort()
        allocation[idx] = best

    return allocation


def run_all_baselines(tasks, servers, time_ref=1.0, cost_ref=1.0, alpha=0.5, seed=None) -> dict:
    """Run every baseline. Returns {name: {'best_allocation','best_fitness','history','runtime','evaluations'}}."""
    runners = {
        "random": lambda: random_allocation(tasks, servers, seed),
        "round_robin": lambda: round_robin(tasks, servers),
        "min_cost": lambda: greedy_min_cost(tasks, servers),
        "min_time": lambda: greedy_min_time(tasks, servers),
        "least_loaded": lambda: least_loaded(tasks, servers),
    }
    results = {}
    for name, run in runners.items():
        start = time.perf_counter()
        alloc = run()
        fit = fitness(tasks, servers, alloc, time_ref, cost_ref, alpha)
        runtime = time.perf_counter() - start
        results[name] = {
            "best_allocation": alloc,
            "best_fitness": fit,
            "history": [fit],
            "runtime": runtime,
            "evaluations": 1,
        }
    return results