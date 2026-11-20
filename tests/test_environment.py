from environment import generate_tasks, get_servers, simulate


def test_empty_allocation_simulates():
    tasks, servers = generate_tasks(5, seed=0), get_servers()
    result = simulate(tasks, servers, [-1] * 5)
    assert result["unallocated"] == 5 and result["total_cost"] == 0
