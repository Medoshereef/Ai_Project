
from math import inf, isfinite
from numbers import Integral

from environment.tasks import Task
from environment.servers import Server

# __________________________________________________________

def can_run(task: Task, server: Server,
            used_cpu: float = 0, used_ram: float = 0) -> bool:
    """Check a task against remaining reserved capacity."""
    return (used_cpu + task.cpu_required <= server.cpu_capacity
            and used_ram + task.ram_required <= server.ram_capacity)

# __________________________________________________________

def get_feasible_servers(task: Task, servers: list[Server],
                            used_cpu=None, used_ram=None) -> list[int]:
    """Pass per-server reserved totals when building a partial allocation."""
    if used_cpu is None:
        used_cpu = [0] * len(servers)
    if used_ram is None:
        used_ram = [0] * len(servers)
    if len(used_cpu) != len(servers) or len(used_ram) != len(servers):
        raise ValueError("Resource totals must match the server count.")
    return [i for i, server in enumerate(servers)
            if can_run(task, server, used_cpu[i], used_ram[i])]

# _____________________________________________________________

def _check_structure(tasks, servers, allocation):
    if len(allocation) != len(tasks):
        raise ValueError("Each task needs one allocation entry (use -1 if unallocated).")
    for index in allocation:
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise ValueError("Server indices must be integers.")
        if index < -1 or index >= len(servers):
            raise ValueError("Invalid server index; use -1 or an existing server index.")

# _________________________________________________________________

def _resource_totals(tasks, servers, allocation):
    cpu = [0] * len(servers)
    ram = [0.0] * len(servers)
    for task, index in zip(tasks, allocation):
        if index != -1:
            cpu[index] += task.cpu_required
            ram[index] += task.ram_required
    return cpu, ram

# ____________________________________________________________________

def validate_allocation(tasks: list[Task], servers: list[Server],
                        allocation: list[int]) -> bool:
    """True for resource-feasible allocations, including partial (-1) ones."""
    try:
        _check_structure(tasks, servers, allocation)
    except ValueError:
        return False
    cpu, ram = _resource_totals(tasks, servers, allocation)
    return all(cpu[i] <= server.cpu_capacity and ram[i] <= server.ram_capacity
               for i, server in enumerate(servers))

# ______________________________________________________________________

def execution_time(task: Task, server: Server) -> float:
    if not can_run(task, server):
        raise ValueError("Task requirements exceed server capacity.")
    if not isfinite(server.processing_speed) or server.processing_speed <= 0:
        raise ValueError("Server speed must be finite and positive.")
    return task.workload / server.processing_speed

# _____________________________________________________________________

def execution_cost(task: Task, server: Server) -> float:
    return execution_time(task, server) * server.cost_per_second

# ______________________________________________________________________

def simulate(tasks: list[Task], servers: list[Server],
             allocation: list[int]) -> dict:
    _check_structure(tasks, servers, allocation)
    if not validate_allocation(tasks, servers, allocation):
        raise ValueError("Total reserved CPU or RAM exceeds server capacity.")

    cpu, ram = _resource_totals(tasks, servers, allocation)
    busy = [0.0] * len(servers)
    schedule = []
    for task, index in zip(tasks, allocation):
        if index == -1:
            continue  # Never index servers[-1] for an unallocated task.
        server = servers[index]
        duration = execution_time(task, server)
        start = busy[index]
        busy[index] += duration
        schedule.append({
            "task_id": task.task_id, "server_id": server.server_id,
            "server_index": int(index), "start_time": start,
            "finish_time": busy[index], "waiting_time": start,
            "execution_time": duration,
            "cost": duration * server.cost_per_second,
        })

    cpu_capacity = sum(server.cpu_capacity for server in servers)
    ram_capacity = sum(server.ram_capacity for server in servers)
    return {
        "schedule": schedule,
        "server_busy_time": busy,
        "server_cpu_used": cpu,
        "server_ram_used": ram,
        "total_cost": sum(busy[i] * server.cost_per_second
                          for i, server in enumerate(servers)),
        "makespan": max(busy, default=0.0),
        "cpu_utilization": 100 * sum(cpu) / cpu_capacity if cpu_capacity else 0.0,
        "ram_utilization": 100 * sum(ram) / ram_capacity if ram_capacity else 0.0,
        "unallocated": sum(index == -1 for index in allocation),
    }

# ________________________________________________________________

def fitness(tasks: list[Task], servers: list[Server], allocation: list[int],
            time_ref: float = 1.0, cost_ref: float = 1.0,
            alpha: float = 0.5) -> float:

    if not all(isfinite(value) and value > 0 for value in (time_ref, cost_ref)):
        raise ValueError("References must be finite and positive.")
    if not isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")
    if not validate_allocation(tasks, servers, allocation):
        return inf

    result = simulate(tasks, servers, allocation)
    base = (alpha * result["makespan"] / time_ref
            + (1 - alpha) * result["total_cost"] / cost_ref)
    max_time = 0.0
    max_cost = 0.0
    for task in tasks:
        eligible = get_feasible_servers(task, servers)
        durations = [execution_time(task, servers[i]) for i in eligible]
        costs = [duration * servers[i].cost_per_second
                 for i, duration in zip(eligible, durations)]
        max_time += max(durations, default=0.0)
        max_cost += max(costs, default=0.0)
    penalty = 1 + alpha * max_time / time_ref + (1 - alpha) * max_cost / cost_ref
    return base + penalty * result["unallocated"]
