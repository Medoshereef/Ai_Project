import random
import time

from environment import can_run, simulate_server_metrics, validate_allocation


def _is_over(evals, max_evals, deadline):
    return (max_evals is not None and evals >= max_evals) or (
        deadline is not None and time.perf_counter() >= deadline
    )


def _incremental_hill_climb(
    current,
    tasks,
    servers,
    max_steps,
    time_ref,
    cost_ref,
    alpha,
    max_evals,
    rng,
    deadline=None,
    sample_size=16,
):
    local_rng = rng if rng is not None else random.Random(0)
    n_servers, n_tasks = len(servers), len(tasks)

    srv_mk = [0.0] * n_servers
    srv_cost = [0.0] * n_servers
    for s in range(n_servers):
        s_tasks = [tasks[i] for i in range(n_tasks) if current[i] == s]
        if s_tasks:
            srv_mk[s], srv_cost[s] = simulate_server_metrics(s_tasks, servers[s])

    makespan = max(srv_mk, default=0.0)
    total_cost = sum(srv_cost)
    current_fit = alpha * makespan / time_ref + (1 - alpha) * total_cost / cost_ref
    evals = 1

    cost_rate = [srv.cost_per_second / srv.processing_speed for srv in servers]
    feasible_by_task = [[s for s, srv in enumerate(servers) if can_run(t, srv)] for t in tasks]

    def try_pair(s1, mk1, c1, s2, list2):
        nonlocal evals, makespan, total_cost, current_fit
        mk2, c2 = simulate_server_metrics(list2, servers[s2])
        cand_cost = total_cost - srv_cost[s1] - srv_cost[s2] + c1 + c2
        other_mk = max((srv_mk[k] for k in range(n_servers) if k not in (s1, s2)), default=0.0)
        cand_mk = max(mk1, mk2, other_mk)
        cand_fit = alpha * cand_mk / time_ref + (1 - alpha) * cand_cost / cost_ref
        evals += 1
        if cand_fit >= current_fit - 1e-12:
            return False
        srv_mk[s1], srv_cost[s1] = mk1, c1
        srv_mk[s2], srv_cost[s2] = mk2, c2
        makespan, total_cost, current_fit = cand_mk, cand_cost, cand_fit
        return True

    for _ in range(max_steps):
        if _is_over(evals, max_evals, deadline):
            break
        improved = False

        bottlenecks = {s for s, mk in enumerate(srv_mk) if mk >= makespan - 1e-12} if alpha > 0 else set()
        move_pairs = []
        for i in range(n_tasks):
            old_s = current[i]
            if old_s == -1 or (alpha >= 0.5 and old_s not in bottlenecks):
                continue
            targets = [
                s for s in feasible_by_task[i]
                if s != old_s and (alpha >= 0.5 or old_s in bottlenecks or cost_rate[s] < cost_rate[old_s])
            ]
            targets.sort(key=lambda s: (srv_mk[s], cost_rate[s]) if alpha >= 0.5 else (cost_rate[s], srv_mk[s]))
            move_pairs.extend((i, s) for s in targets)

        if len(move_pairs) > sample_size:
            head = 0 if alpha == 0.0 else min(4, sample_size)
            tail = move_pairs[head:]
            local_rng.shuffle(tail)
            move_pairs = move_pairs[:head] + tail[:sample_size - head]
        else:
            local_rng.shuffle(move_pairs)

        without_cache = {}
        for i, s in move_pairs:
            if _is_over(evals, max_evals, deadline):
                break
            old_s = current[i]
            if i not in without_cache:
                without_cache[i] = simulate_server_metrics(
                    [tasks[k] for k in range(n_tasks) if current[k] == old_s and k != i],
                    servers[old_s],
                )
            mk1, c1 = without_cache[i]
            list2 = [tasks[k] for k in range(n_tasks) if current[k] == s or k == i]
            if try_pair(old_s, mk1, c1, s, list2):
                current[i] = s
                improved = True
                break

        if improved:
            continue
        if alpha == 0.0 or _is_over(evals, max_evals, deadline):
            break

        bottleneck_tasks = [i for i in range(n_tasks) if current[i] in bottlenecks]
        if bottleneck_tasks:
            for _ in range(max(4, sample_size // 2)):
                if _is_over(evals, max_evals, deadline):
                    break
                i = local_rng.choice(bottleneck_tasks)
                s1 = current[i]
                others = [j for j in range(n_tasks) if current[j] not in (-1, s1)]
                if not others:
                    break
                j = local_rng.choice(others)
                s2 = current[j]
                if not (can_run(tasks[i], servers[s2]) and can_run(tasks[j], servers[s1])):
                    continue

                # Rebuild each server's task list in task-index order after the swap.
                # Replacing task i with task j in its old list position changes the
                # simulator's FIFO order and can make the incremental score incorrect.
                list1 = [
                    tasks[k] for k in range(n_tasks)
                    if (current[k] == s1 and k != i) or k == j
                ]
                list2 = [
                    tasks[k] for k in range(n_tasks)
                    if (current[k] == s2 and k != j) or k == i
                ]
                mk1, c1 = simulate_server_metrics(list1, servers[s1])
                if try_pair(s1, mk1, c1, s2, list2):
                    current[i], current[j] = s2, s1
                    improved = True
                    break

        if not improved:
            break

    return current, current_fit, evals


def hill_climb(
    individual,
    tasks,
    servers,
    fitness_fn,
    max_steps=50,
    *,
    time_ref=None,
    cost_ref=None,
    alpha=0.5,
    max_evals=None,
    rng=None,
    deadline=None,
    sample_size=16,
    return_stats=False,
):
    current = individual.copy()
    if not validate_allocation(tasks, servers, current):
        raise ValueError("Individual must be resource-feasible.")

    if max_evals is not None and max_evals <= 0:
        return (current, fitness_fn(current), 1) if return_stats else current

    if time_ref is not None and cost_ref is not None and -1 not in current:
        best, best_fit, evals = _incremental_hill_climb(
            current, tasks, servers, max_steps, time_ref, cost_ref, alpha,
            max_evals, rng, deadline=deadline, sample_size=sample_size,
        )
        return (best, best_fit, evals) if return_stats else best

    local_rng = rng if rng is not None else random.Random(0)
    current_fit = fitness_fn(current)
    evals = 1
    n_servers = len(servers)

    for _ in range(max_steps):
        if _is_over(evals, max_evals, deadline):
            break
        improved = False
        moves = [
            (i, s)
            for i, task in enumerate(tasks)
            for s in range(n_servers)
            if current[i] != s and can_run(task, servers[s])
        ]
        local_rng.shuffle(moves)
        for i, s in moves[:sample_size]:
            if _is_over(evals, max_evals, deadline):
                break
            candidate = current.copy()
            candidate[i] = s
            score = fitness_fn(candidate)
            evals += 1
            if score < current_fit:
                current, current_fit = candidate, score
                improved = True
                break
        if not improved:
            break

    return (current, current_fit, evals) if return_stats else current
