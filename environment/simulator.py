
from heapq import heappop, heappush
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
    n_servers = len(servers)
    for index in allocation:
        if type(index) is not int and (isinstance(index, bool) or not isinstance(index, Integral)):
            raise ValueError("Server indices must be integers.")
        if index < -1 or index >= n_servers:
            raise ValueError("Invalid server index; use -1 or an existing server index.")

# _________________________________________________________________

def resource_totals(tasks, servers, allocation):
    """Return total assigned CPU and RAM per server for a given allocation."""
    cpu = [0] * len(servers)
    ram = [0.0] * len(servers)
    for task, index in zip(tasks, allocation):
        if index != -1:
            cpu[index] += task.cpu_required
            ram[index] += task.ram_required
    return cpu, ram


# Keep private alias for backwards compatibility if any external script imports it.
_resource_totals = resource_totals

# ____________________________________________________________________

def validate_allocation(tasks: list[Task], servers: list[Server],
                        allocation: list[int]) -> bool:
    """True when structure is valid and every allocated task fits its assigned server."""
    try:
        _check_structure(tasks, servers, allocation)
    except ValueError:
        return False
    return all(
        index == -1 or can_run(task, servers[index])
        for task, index in zip(tasks, allocation)
    )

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

def simulate_server_metrics(server_tasks: list[Task], server: Server) -> tuple[float, float]:
    """Run event-driven timeline simulation on a single server, returning (makespan, cost)."""
    if not isfinite(server.processing_speed) or server.processing_speed <= 0:
        raise ValueError("Server speed must be finite and positive.")
    if not server_tasks:
        return 0.0, 0.0

    cap_cpu = server.cpu_capacity
    cap_ram = server.ram_capacity
    speed = server.processing_speed
    active: list[tuple[float, int, float]] = []
    used_cpu = 0
    used_ram = 0.0
    current_time = 0.0
    total_duration = 0.0
    max_finish = 0.0

    for task in server_tasks:
        t_cpu = task.cpu_required
        t_ram = task.ram_required
        if t_cpu > cap_cpu or t_ram > cap_ram:
            raise ValueError("Task requirements exceed server capacity.")
        while used_cpu + t_cpu > cap_cpu or used_ram + t_ram > cap_ram:
            fin, c, r = heappop(active)
            used_cpu -= c
            used_ram -= r
            if fin > current_time:
                current_time = fin
            while active and active[0][0] <= current_time:
                _, c2, r2 = heappop(active)
                used_cpu -= c2
                used_ram -= r2

        duration = task.workload / speed
        finish = current_time + duration
        heappush(active, (finish, t_cpu, t_ram))
        used_cpu += t_cpu
        used_ram += t_ram
        total_duration += duration
        if finish > max_finish:
            max_finish = finish

    return max_finish, total_duration * server.cost_per_second


# ______________________________________________________________________

def simulate(tasks: list[Task], servers: list[Server],
             allocation: list[int]) -> dict:
    """Simulate concurrent task execution with event-driven CPU/RAM release on finish."""
    _check_structure(tasks, servers, allocation)

    n_servers = len(servers)
    for task, index in zip(tasks, allocation):
        if index != -1 and not can_run(task, servers[index]):
            raise ValueError("Task requirements exceed server capacity.")

    active: list[list[tuple[float, int, float]]] = [[] for _ in range(n_servers)]
    used_cpu = [0] * n_servers
    used_ram = [0.0] * n_servers
    peak_cpu = [0] * n_servers
    peak_ram = [0.0] * n_servers
    server_time = [0.0] * n_servers
    server_makespan = [0.0] * n_servers
    server_work_duration = [0.0] * n_servers
    cpu_time_sum = 0.0
    ram_time_sum = 0.0
    schedule = []

    for task, index in zip(tasks, allocation):
        if index == -1:
            continue  # Never index servers[-1] for an unallocated task.
        server = servers[index]
        duration = execution_time(task, server)
        cap_cpu = server.cpu_capacity
        cap_ram = server.ram_capacity
        t_cpu = task.cpu_required
        t_ram = task.ram_required
        heap = active[index]
        now = server_time[index]

        while used_cpu[index] + t_cpu > cap_cpu or used_ram[index] + t_ram > cap_ram:
            fin, c, r = heappop(heap)
            used_cpu[index] -= c
            used_ram[index] -= r
            if fin > now:
                now = fin
            while heap and heap[0][0] <= now:
                _, c2, r2 = heappop(heap)
                used_cpu[index] -= c2
                used_ram[index] -= r2

        server_time[index] = now
        finish = now + duration
        heappush(heap, (finish, t_cpu, t_ram))
        used_cpu[index] += t_cpu
        used_ram[index] += t_ram
        if used_cpu[index] > peak_cpu[index]:
            peak_cpu[index] = used_cpu[index]
        if used_ram[index] > peak_ram[index]:
            peak_ram[index] = used_ram[index]

        server_work_duration[index] += duration
        if finish > server_makespan[index]:
            server_makespan[index] = finish
        cpu_time_sum += t_cpu * duration
        ram_time_sum += t_ram * duration

        schedule.append({
            "task_id": task.task_id, "server_id": server.server_id,
            "server_index": int(index), "start_time": now,
            "finish_time": finish, "waiting_time": now,
            "execution_time": duration,
            "cost": duration * server.cost_per_second,
        })

    makespan = max(server_makespan, default=0.0)
    cpu_capacity = sum(server.cpu_capacity for server in servers)
    ram_capacity = sum(server.ram_capacity for server in servers)
    return {
        "schedule": schedule,
        "server_busy_time": server_makespan,
        "server_cpu_used": peak_cpu,
        "server_ram_used": peak_ram,
        "total_cost": sum(server_work_duration[i] * server.cost_per_second
                          for i, server in enumerate(servers)),
        "makespan": makespan,
        "cpu_utilization": 100 * cpu_time_sum / (makespan * cpu_capacity) if makespan > 0 and cpu_capacity else 0.0,
        "ram_utilization": 100 * ram_time_sum / (makespan * ram_capacity) if makespan > 0 and ram_capacity else 0.0,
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

    try:
        _check_structure(tasks, servers, allocation)
    except ValueError:
        return inf

    n_servers = len(servers)
    for server in servers:
        if not isfinite(server.processing_speed) or server.processing_speed <= 0:
            raise ValueError("Server speed must be finite and positive.")

    server_tasks: list[list[Task]] = [[] for _ in range(n_servers)]
    unallocated_tasks: list[Task] = []

    for task, index in zip(tasks, allocation):
        if index == -1:
            unallocated_tasks.append(task)
        else:
            server = servers[index]
            if task.cpu_required > server.cpu_capacity or task.ram_required > server.ram_capacity:
                return inf
            server_tasks[index].append(task)

    makespan = 0.0
    total_cost = 0.0
    for i, server in enumerate(servers):
        if server_tasks[i]:
            srv_mk, srv_cost = simulate_server_metrics(server_tasks[i], server)
            if srv_mk > makespan:
                makespan = srv_mk
            total_cost += srv_cost

    base = alpha * makespan / time_ref + (1 - alpha) * total_cost / cost_ref

    if not unallocated_tasks:
        return base

    # Linear per-task penalty for unallocated tasks.
    penalty = 0.0
    for task in unallocated_tasks:
        max_time = 0.0
        max_cost = 0.0
        for server in servers:
            if task.cpu_required <= server.cpu_capacity and task.ram_required <= server.ram_capacity:
                duration = task.workload / server.processing_speed
                cost = duration * server.cost_per_second
                if duration > max_time:
                    max_time = duration
                if cost > max_cost:
                    max_cost = cost
        penalty += 1.0 + alpha * max_time / time_ref + (1 - alpha) * max_cost / cost_ref

    return base + penalty
