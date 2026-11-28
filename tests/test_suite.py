import math
import random
import unittest

from algorithms.ga import GAConfig, run_ga
from algorithms.local_search import hill_climb
from algorithms.ma import MAConfig, run_ma
from algorithms.operators import (
    crossover,
    mutate,
    random_individual,
    repair,
    two_point_crossover,
)
from baselines.heuristics import run_all_baselines
from environment import (
    Server,
    Task,
    fitness,
    generate_tasks,
    get_servers,
    simulate,
    validate_allocation,
)


class TestTimelineSimulator(unittest.TestCase):
    def test_concurrent_execution_and_release_on_finish(self):
        servers = [Server(server_id=0, cpu_capacity=4, ram_capacity=8, processing_speed=1000, cost_per_second=0.1)]
        tasks = [
            Task(task_id=0, cpu_required=2, ram_required=4, workload=4000),  # dur=4
            Task(task_id=1, cpu_required=2, ram_required=4, workload=1000),  # dur=1 (concurrent at t=0)
            Task(task_id=2, cpu_required=2, ram_required=4, workload=2000),  # dur=2 (starts at t=1 when task 1 finishes)
        ]
        sim = simulate(tasks, servers, [0, 0, 0])
        self.assertEqual(sim["unallocated"], 0)
        self.assertAlmostEqual(sim["schedule"][0]["start_time"], 0.0)
        self.assertAlmostEqual(sim["schedule"][1]["start_time"], 0.0)
        self.assertAlmostEqual(sim["schedule"][2]["start_time"], 1.0)
        self.assertAlmostEqual(sim["makespan"], 4.0)
        self.assertAlmostEqual(sim["total_cost"], (4.0 + 1.0 + 2.0) * 0.1)
        self.assertTrue(0.0 <= sim["cpu_utilization"] <= 100.0)
        self.assertTrue(0.0 <= sim["ram_utilization"] <= 100.0)

    def test_200_tasks_fully_allocatable(self):
        tasks, servers = generate_tasks(200, seed=0), get_servers()
        alloc = [len(servers) - 1] * 200  # Server 4 fits every generated task (max 8 CPU / 16 RAM)
        self.assertTrue(validate_allocation(tasks, servers, alloc))
        sim = simulate(tasks, servers, alloc)
        self.assertEqual(sim["unallocated"], 0)
        self.assertTrue(0.0 < sim["cpu_utilization"] <= 100.0)

    def test_validation_and_fitness_edge_cases(self):
        tasks, servers = generate_tasks(3, seed=1), get_servers()
        self.assertFalse(validate_allocation(tasks, servers, [0, 0]))
        self.assertFalse(validate_allocation(tasks, servers, [True, 0, 0]))
        self.assertFalse(validate_allocation(tasks, servers, [0, 0, 99]))
        self.assertEqual(fitness(tasks, servers, [0, 0, 99]), math.inf)

        with self.assertRaises(ValueError):
            fitness(tasks, servers, [-1, -1, -1], time_ref=0.0)
        with self.assertRaises(ValueError):
            fitness(tasks, servers, [-1, -1, -1], alpha=1.5)

    def test_unallocated_penalty_is_linear_not_quadratic(self):
        servers = [Server(server_id=0, cpu_capacity=4, ram_capacity=8, processing_speed=1000, cost_per_second=0.1)]
        tasks = [Task(task_id=i, cpu_required=2, ram_required=4, workload=1000) for i in range(4)]
        f_none = fitness(tasks, servers, [0, 0, 0, 0], time_ref=10.0, cost_ref=10.0, alpha=0.5)
        f_one = fitness(tasks, servers, [0, 0, 0, -1], time_ref=10.0, cost_ref=10.0, alpha=0.5)
        f_two = fitness(tasks, servers, [0, 0, -1, -1], time_ref=10.0, cost_ref=10.0, alpha=0.5)
        f_all_unalloc = fitness(tasks, servers, [-1, -1, -1, -1], time_ref=10.0, cost_ref=10.0, alpha=0.5)
        # All 4 identical unallocated tasks should equal 4x the single-task penalty (exact linearity).
        single_pen = fitness([tasks[0]], servers, [-1], time_ref=10.0, cost_ref=10.0, alpha=0.5)
        self.assertAlmostEqual(f_all_unalloc, 4.0 * single_pen)
        self.assertGreater(f_one, f_none)
        self.assertGreater(f_two, f_one)


class TestOperatorsAndLocalSearch(unittest.TestCase):
    def test_operators_preserve_feasibility_and_valid_genes(self):
        tasks, servers = generate_tasks(30, seed=7), get_servers()
        rng = random.Random(7)
        p1 = random_individual(tasks, servers, rng)
        p2 = random_individual(tasks, servers, rng)
        self.assertTrue(validate_allocation(tasks, servers, p1))
        self.assertEqual(p1.count(-1), 0)

        c1 = crossover(p1, p2, rng)
        c2 = two_point_crossover(p1, p2, rng)
        self.assertTrue(validate_allocation(tasks, servers, c1))
        self.assertTrue(validate_allocation(tasks, servers, c2))

        # repair should keep every valid gene untouched and only fix -1 / oversized genes
        damaged = list(p1)
        damaged[0] = -1
        damaged[1] = 0  # might be invalid on server 0 (2 CPU, 4 RAM) if task requires more
        repaired = repair(damaged, tasks, servers, rng)
        self.assertTrue(validate_allocation(tasks, servers, repaired))
        self.assertNotEqual(repaired[0], -1)
        for i in range(2, len(tasks)):
            self.assertEqual(repaired[i], p1[i])

        self.assertEqual(mutate(p1, tasks, servers, 0.0, rng), p1)
        mutated = mutate(p1, tasks, servers, 0.2, rng)
        self.assertTrue(validate_allocation(tasks, servers, mutated))

    def test_hill_climb_rejects_infeasible_and_never_worsens(self):
        tasks, servers = generate_tasks(25, seed=3), get_servers()
        rng = random.Random(3)
        ind = random_individual(tasks, servers, rng)
        for alpha in (0.0, 0.5, 1.0):
            eval_fn = lambda a, al=alpha: fitness(tasks, servers, a, 20.0, 5.0, al)
            start_fit = eval_fn(ind)
            improved, best_fit, evals = hill_climb(
                ind, tasks, servers, eval_fn, max_steps=5,
                time_ref=20.0, cost_ref=5.0, alpha=alpha, max_evals=100, rng=rng,
                sample_size=12, return_stats=True,
            )
            self.assertTrue(validate_allocation(tasks, servers, improved))
            self.assertLessEqual(best_fit, start_fit + 1e-12)
            self.assertAlmostEqual(best_fit, eval_fn(improved))
            self.assertLessEqual(evals, 100)

        # Failed scan cap: 1 step on a cost-optimal individual should evaluate <= 1 + sample_size
        cost_opt = [0 if t.cpu_required <= 2 and t.ram_required <= 4 else 1 for t in tasks]
        cost_opt = repair(cost_opt, tasks, servers, rng)
        for i, t in enumerate(tasks):
            cost_opt[i] = min(
                [s for s, srv in enumerate(servers) if t.cpu_required <= srv.cpu_capacity and t.ram_required <= srv.ram_capacity],
                key=lambda s: servers[s].cost_per_second / servers[s].processing_speed,
            )
        _, _, evals_capped = hill_climb(
            cost_opt, tasks, servers, lambda a: fitness(tasks, servers, a, 20.0, 5.0, 0.0),
            max_steps=5, time_ref=20.0, cost_ref=5.0, alpha=0.0, sample_size=12, return_stats=True,
        )
        self.assertLessEqual(evals_capped, 13)

        with self.assertRaises(ValueError):
            hill_climb([99] * len(tasks), tasks, servers, lambda a: fitness(tasks, servers, a))


class TestBaselinesAndAlgorithms(unittest.TestCase):
    def test_baselines_non_redundant_and_feasible(self):
        tasks, servers = generate_tasks(40, seed=2), get_servers()
        res = run_all_baselines(tasks, servers, time_ref=20.0, cost_ref=10.0, alpha=0.5, seed=2)
        self.assertEqual(set(res.keys()), {"random", "round_robin", "min_cost", "min_time", "least_loaded"})
        for name, item in res.items():
            self.assertTrue(validate_allocation(tasks, servers, item["best_allocation"]), msg=name)
            self.assertEqual(item["best_allocation"].count(-1), 0, msg=name)
        self.assertNotEqual(res["min_cost"]["best_allocation"], res["min_time"]["best_allocation"])
        self.assertNotEqual(res["min_cost"]["best_allocation"], res["least_loaded"]["best_allocation"])

    def test_ga_and_ma_equal_budget_and_history(self):
        tasks, servers = generate_tasks(30, seed=5), get_servers()
        budget = 400
        ga = run_ga(
            tasks, servers,
            GAConfig(population_size=20, generations=50, alpha=0.5, seed=5, max_evaluations=budget),
            time_ref=20.0, cost_ref=10.0,
        )
        ma = run_ma(
            tasks, servers,
            MAConfig(population_size=20, generations=50, alpha=0.5, seed=5, max_evaluations=budget, local_search_rate=0.2, local_search_steps=3),
            time_ref=20.0, cost_ref=10.0,
        )
        for res in (ga, ma):
            self.assertEqual(
                set(res.keys()),
                {"best_allocation", "best_fitness", "history", "runtime", "evaluations"},
            )
            self.assertTrue(validate_allocation(tasks, servers, res["best_allocation"]))
            self.assertEqual(res["best_allocation"].count(-1), 0)
            self.assertLessEqual(res["evaluations"], budget)
            self.assertAlmostEqual(
                res["best_fitness"],
                fitness(tasks, servers, res["best_allocation"], 20.0, 10.0, 0.5),
            )
            self.assertTrue(
                all(res["history"][i] >= res["history"][i + 1] for i in range(len(res["history"]) - 1))
            )

    def test_ga_and_ma_respect_max_runtime(self):
        tasks, servers = generate_tasks(40, seed=4), get_servers()
        budget_s = 0.05
        ga = run_ga(
            tasks, servers,
            GAConfig(population_size=20, generations=10000, alpha=0.5, seed=4, max_runtime=budget_s),
            time_ref=20.0, cost_ref=10.0,
        )
        ma = run_ma(
            tasks, servers,
            MAConfig(population_size=20, generations=10000, alpha=0.5, seed=4, max_runtime=budget_s, local_search_rate=0.2, local_search_steps=3),
            time_ref=20.0, cost_ref=10.0,
        )
        for res in (ga, ma):
            self.assertTrue(validate_allocation(tasks, servers, res["best_allocation"]))
            self.assertLess(res["runtime"], 0.25)

    def test_ma_applies_local_search_to_best_children_only(self):
        from unittest.mock import patch
        import algorithms.ma as ma_mod

        tasks, servers = generate_tasks(20, seed=1), get_servers()
        seen_inputs = []
        orig_hc = ma_mod.hill_climb

        def spy_hc(ind, *args, **kwargs):
            seen_inputs.append(fitness(tasks, servers, ind, 20.0, 10.0, 0.5))
            return orig_hc(ind, *args, **kwargs)

        with patch.object(ma_mod, "hill_climb", side_effect=spy_hc):
            run_ma(
                tasks, servers,
                MAConfig(population_size=20, generations=3, alpha=0.5, seed=1, local_search_rate=0.1, local_search_steps=1),
                time_ref=20.0, cost_ref=10.0,
            )
        # 18 non-elite children * 0.1 -> top 2 per generation * 3 generations = 6 calls
        self.assertEqual(len(seen_inputs), 6)


if __name__ == "__main__":
    unittest.main()
