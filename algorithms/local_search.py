
import random
import time

from environment import can_run, simulate_server_metrics, validate_allocation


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
    """Objective-aware, bounded first-improvement local search using 2-server delta evals."""
    local_rng = rng if rng is not None else random.Random(0)
    n_servers = len(servers)
    n_tasks = len(tasks)
    server_tasks = [[] for _ in range(n_servers)]
    for idx, s in enumerate(current):
        if s != -1:
            server_tasks[s].append(tasks[idx])

    srv_mk = [0.0] * n_servers
    srv_cost = [0.0] * n_servers
    for s in range(n_servers):
        if server_tasks[s]:
            srv_mk[s], srv_cost[s] = simulate_server_metrics(server_tasks[s], servers[s])

    makespan = max(srv_mk, default=0.0)
    total_cost = sum(srv_cost)
    current_fit = alpha * makespan / time_ref + (1 - alpha) * total_cost / cost_ref
    evals = 1

    cost_rate = [srv.cost_per_second / srv.processing_speed for srv in servers]
    feasible_by_task = [
        [s for s, srv in enumerate(servers) if can_run(t, srv)]
        for t in tasks
    ]

    for _ in range(max_steps):
        if (max_evals is not None and evals >= max_evals) or (deadline is not None and time.perf_counter() >= deadline):
            break
        improved = False

        # Build objective-aware candidate moves (i, target_server):
        # - alpha == 0: only move tasks to strictly cheaper servers (no bottleneck moves)
        # - 0 < alpha < 0.5 (low alpha): prioritize cheaper servers + bottleneck-server moves
        # - alpha >= 0.5: move tasks off bottleneck server(s) only
        move_pairs = []
        if alpha == 0.0:
            for i in range(n_tasks):
                old_s = current[i]
                if old_s == -1:
                    continue
                old_rate = cost_rate[old_s]
                cheaper = [s for s in feasible_by_task[i] if s != old_s and cost_rate[s] < old_rate]
                if cheaper:
                    cheaper.sort(key=cost_rate.__getitem__)
                    move_pairs.append((i, cheaper[0]))
                    for s in cheaper[1:]:
                        move_pairs.append((i, s))
        elif alpha < 0.5:
            bottleneck_servers = {s for s, mk in enumerate(srv_mk) if mk >= makespan - 1e-12}
            for i in range(n_tasks):
                old_s = current[i]
                if old_s == -1:
                    continue
                old_rate = cost_rate[old_s]
                on_bottleneck = old_s in bottleneck_servers
                targets = [
                    s for s in feasible_by_task[i]
                    if s != old_s and (cost_rate[s] < old_rate or on_bottleneck)
                ]
                targets.sort(key=lambda s: (cost_rate[s], srv_mk[s]))
                for s in targets:
                    move_pairs.append((i, s))
        else:
            bottleneck_servers = {s for s, mk in enumerate(srv_mk) if mk >= makespan - 1e-12}
            for i in range(n_tasks):
                old_s = current[i]
                if old_s == -1 or old_s not in bottleneck_servers:
                    continue
                targets = [s for s in feasible_by_task[i] if s != old_s]
                targets.sort(key=lambda s: (srv_mk[s], cost_rate[s]))
                for s in targets:
                    move_pairs.append((i, s))

        # Cap failed scan cost by sampling at most `sample_size` moves per step.
        if len(move_pairs) > sample_size:
            if alpha == 0.0:
                local_rng.shuffle(move_pairs)
                sampled_moves = move_pairs[:sample_size]
            else:
                # Keep top heuristic candidates and randomize the rest to preserve diversity.
                head = min(4, sample_size)
                tail = move_pairs[head:]
                local_rng.shuffle(tail)
                sampled_moves = move_pairs[:head] + tail[: sample_size - head]
        else:
            sampled_moves = move_pairs
            local_rng.shuffle(sampled_moves)

        # Cache server-without-task metrics per (i, old_s) within step if repeated.
        without_cache: dict[int, tuple[float, float]] = {}

        for i, s in sampled_moves:
            if (max_evals is not None and evals >= max_evals) or (deadline is not None and time.perf_counter() >= deadline):
                break
            old_s = current[i]
            if old_s == s:
                continue
            if i not in without_cache:
                old_list_without = [tasks[k] for k in range(n_tasks) if current[k] == old_s and k != i]
                without_cache[i] = simulate_server_metrics(old_list_without, servers[old_s])
            new_old_mk, new_old_cost = without_cache[i]

            new_s_list = [tasks[k] for k in range(n_tasks) if current[k] == s or k == i]
            new_s_mk, new_s_cost = simulate_server_metrics(new_s_list, servers[s])

            cand_cost = total_cost - srv_cost[old_s] - srv_cost[s] + new_old_cost + new_s_cost
            cand_mk = max(
                new_old_mk,
                new_s_mk,
                max((srv_mk[k] for k in range(n_servers) if k != old_s and k != s), default=0.0),
            )
            cand_fit = alpha * cand_mk / time_ref + (1 - alpha) * cand_cost / cost_ref
            evals += 1

            if cand_fit < current_fit - 1e-12:
                current[i] = s
                srv_mk[old_s], srv_cost[old_s] = new_old_mk, new_old_cost
                srv_mk[s], srv_cost[s] = new_s_mk, new_s_cost
                makespan, total_cost, current_fit = cand_mk, cand_cost, cand_fit
                improved = True
                break

        if improved or alpha == 0.0:
            if not improved:
                break
            continue

        if (max_evals is not None and evals >= max_evals) or (deadline is not None and time.perf_counter() >= deadline):
            break

        # Sampled pairwise swaps (only when alpha > 0 and single moves found no improvement).
        swap_budget = max(4, sample_size // 2)
        bottleneck_tasks = [i for i in range(n_tasks) if current[i] != -1 and srv_mk[current[i]] >= makespan - 1e-12]
        other_tasks = [j for j in range(n_tasks) if current[j] != -1 and current[j] != current[bottleneck_tasks[0]]] if bottleneck_tasks else []
        if bottleneck_tasks and other_tasks:
            for _ in range(swap_budget):
                if (max_evals is not None and evals >= max_evals) or (deadline is not None and time.perf_counter() >= deadline):
                    break
                i = local_rng.choice(bottleneck_tasks)
                s1 = current[i]
                candidates_j = [j for j in range(n_tasks) if current[j] not in (-1, s1)]
                if not candidates_j:
                    break
                j = local_rng.choice(candidates_j)
                s2 = current[j]
                if not (can_run(tasks[i], servers[s2]) and can_run(tasks[j], servers[s1])):
                    continue

                new_s1_list = [
                    tasks[j] if k == i else tasks[k]
                    for k in range(n_tasks) if current[k] == s1
                ]
                new_s2_list = [
                    tasks[i] if k == j else tasks[k]
                    for k in range(n_tasks) if current[k] == s2
                ]
                new_s1_mk, new_s1_cost = simulate_server_metrics(new_s1_list, servers[s1])
                new_s2_mk, new_s2_cost = simulate_server_metrics(new_s2_list, servers[s2])

                cand_cost = total_cost - srv_cost[s1] - srv_cost[s2] + new_s1_cost + new_s2_cost
                cand_mk = max(
                    new_s1_mk,
                    new_s2_mk,
                    max((srv_mk[k] for k in range(n_servers) if k != s1 and k != s2), default=0.0),
                )
                cand_fit = alpha * cand_mk / time_ref + (1 - alpha) * cand_cost / cost_ref
                evals += 1

                if cand_fit < current_fit - 1e-12:
                    current[i], current[j] = s2, s1
                    srv_mk[s1], srv_cost[s1] = new_s1_mk, new_s1_cost
                    srv_mk[s2], srv_cost[s2] = new_s2_mk, new_s2_cost
                    makespan, total_cost, current_fit = cand_mk, cand_cost, cand_fit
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
    """Objective-aware, bounded first-improvement hill climbing."""
    current = individual.copy()
    if not validate_allocation(tasks, servers, current):
        raise ValueError("Individual must be resource-feasible.")

    if max_evals is not None and max_evals <= 0:
        if return_stats:
            return current, fitness_fn(current), 1
        return current

    if time_ref is not None and cost_ref is not None and -1 not in current:
        best, best_fit, evals = _incremental_hill_climb(
            current,
            tasks,
            servers,
            max_steps,
            time_ref,
            cost_ref,
            alpha,
            max_evals,
            rng,
            deadline=deadline,
            sample_size=sample_size,
        )
        if return_stats:
            return best, best_fit, evals
        return best

    # Generic fallback path using the provided fitness_fn with sampled checks.
    local_rng = rng if rng is not None else random.Random(0)
    current_fit = fitness_fn(current)
    evals = 1
    n_servers = len(servers)
    n_tasks = len(tasks)

    for _ in range(max_steps):
        if (max_evals is not None and evals >= max_evals) or (deadline is not None and time.perf_counter() >= deadline):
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
            if (max_evals is not None and evals >= max_evals) or (deadline is not None and time.perf_counter() >= deadline):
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

    if return_stats:
        return current, current_fit, evals
    return current
