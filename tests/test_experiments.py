"""Smoke tests for experiments/, statistical analysis and plotting.

Budgets are shrunk so the whole file runs in a few seconds.
"""
import math

import pandas as pd
import pytest

import experiments.parameter_sweep as sweep
import experiments.run_experiments as runner
import numpy as np

from analysis.plots import generate_all_plots, history_on_eval_grid
from baselines.heuristics import run_all_baselines
from environment import generate_tasks, get_servers, simulate
from experiments.statistical_analysis import _paired_wilcoxon, analyze_results, holm_adjust

PERF_COLUMNS = {
    "budget_mode", "task_count", "seed", "alpha", "algorithm", "makespan",
    "total_cost", "avg_completion_time", "avg_waiting_time", "cpu_utilization",
    "ram_utilization", "unallocated", "runtime", "evaluations", "fitness",
}


@pytest.fixture
def tiny_budgets(monkeypatch):
    monkeypatch.setattr(runner, "EVALUATION_BUDGET", 300)
    monkeypatch.setattr(runner, "TIME_BUDGET_BY_SIZE", {20: 0.02})


def _job(task_count, seed, alpha):
    tasks, servers = generate_tasks(task_count, seed=seed), get_servers()
    baselines = run_all_baselines(tasks, servers)
    time_ref = simulate(tasks, servers, baselines["min_time"]["best_allocation"])["makespan"]
    cost_ref = simulate(tasks, servers, baselines["min_cost"]["best_allocation"])["total_cost"]
    return (task_count, seed, alpha, tasks, servers, time_ref, cost_ref, baselines)


@pytest.fixture
def results_dir(tiny_budgets, tmp_path):
    """Perf + history CSVs built from real (tiny) runs: 2 seeds x 2 alphas at 20 tasks."""
    perf, hist = [], []
    for seed in (0, 1):
        for alpha in (0.0, 0.5):
            p, h = runner._run_combo(_job(20, seed, alpha))
            perf += p
            hist += h
    pd.DataFrame(perf).to_csv(tmp_path / "performance_results.csv", index=False)
    pd.DataFrame(hist).to_csv(tmp_path / "convergence_history.csv", index=False)
    return tmp_path


def test_evaluate_solution_reports_all_metrics():
    tasks, servers = generate_tasks(15, seed=0), get_servers()
    res = run_all_baselines(tasks, servers)["min_time"]
    metrics = runner.evaluate_solution(tasks, servers, res)
    assert set(metrics) == {
        "makespan", "total_cost", "avg_completion_time", "avg_waiting_time",
        "cpu_utilization", "ram_utilization", "unallocated", "runtime",
        "evaluations", "fitness",
    }
    assert metrics["unallocated"] == 0
    assert 0 < metrics["cpu_utilization"] <= 100
    assert metrics["avg_completion_time"] <= metrics["makespan"] + 1e-9


def test_run_combo_rows(tiny_budgets):
    perf, hist = runner._run_combo(_job(20, 0, 0.5))
    assert len(perf) == 6                                    # 2 baselines + GA/MA, then GA/MA again
    assert {r["budget_mode"] for r in perf} == {"equal_evaluations", "equal_runtime"}
    assert all(PERF_COLUMNS <= set(r) for r in perf)
    assert all(math.isfinite(r["fitness"]) and r["unallocated"] == 0 for r in perf)
    for r in perf:
        if r["budget_mode"] == "equal_evaluations" and r["algorithm"] in ("GA", "MA"):
            assert r["evaluations"] <= 300
    assert {h["algorithm"] for h in hist} >= {"GA", "MA", "min_time"}


def test_paired_wilcoxon_counts_and_ties():
    x = pd.Series([1.0, 2.0, 3.0, 4.0])
    stat, p, x_better, ties, y_better = _paired_wilcoxon(x, x.copy())
    assert (p, ties, x_better, y_better) == (1.0, 4, 0, 0)

    # x lower in 2 pairs, tied in 1, higher in 1
    y = pd.Series([2.0, 3.0, 3.0, 6.0])
    x = pd.Series([1.0, 5.0, 3.0, 4.0])
    _, p, x_better, ties, y_better = _paired_wilcoxon(x, y)
    assert (x_better, ties, y_better) == (2, 1, 1)
    assert 0 < p <= 1


def test_analyze_results_writes_summary_and_tests(results_dir):
    summary, wilcoxon_df = analyze_results(results_dir)
    assert (results_dir / "statistical_summary.csv").exists()
    assert (results_dir / "wilcoxon_tests.csv").exists()
    assert {"fitness_mean", "fitness_std", "fitness_median"} <= set(summary.columns)
    assert {"MA_vs_GA", "MA_vs_min_time"} == set(wilcoxon_df["comparison"])
    assert (wilcoxon_df["scope"] == "overall").any()
    assert wilcoxon_df["p_value"].between(0, 1).all()


def test_analyze_results_requires_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyze_results(tmp_path)


def test_generate_all_plots_creates_figures(results_dir):
    paths = generate_all_plots(results_dir)
    assert {p.name for p in paths} == {
        "convergence_curves.png", "ga_convergence.png", "ma_convergence.png",
        "cost_makespan_bars.png", "utilization.png", "runtime.png", "ga_vs_ma.png",
    }
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_generate_all_plots_requires_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        generate_all_plots(tmp_path)


def test_parameter_sweep_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(sweep, "SWEEP_TASK_SIZES", [20])
    monkeypatch.setattr(sweep, "SWEEP_SEEDS", [0])
    monkeypatch.setattr(sweep, "SWEEP_EVAL_BUDGET", 200)
    df = sweep.run_parameter_sweep(tmp_path)
    assert (tmp_path / "parameter_sweep.csv").exists()
    assert set(df["algorithm"]) == {"GA", "MA"}
    expected_ga = len(sweep._variants("GA"))
    expected_ma = len(sweep._variants("MA"))
    assert (df["algorithm"] == "GA").sum() == expected_ga
    assert (df["algorithm"] == "MA").sum() == expected_ma
    assert len(df) == expected_ga + expected_ma              # one task size, one seed
    assert df["fitness"].map(math.isfinite).all()


def test_history_on_eval_grid_maps_generations_to_evaluations():
    grid = np.array([40.0, 140.0, 240.0, 340.0, 1000.0])
    # 4 history points spread linearly from 40 to 340 evaluations, then held flat
    out = history_on_eval_grid([4.0, 3.0, 2.0, 1.0], total_evals=340, initial_evals=40, grid=grid)
    assert out.tolist() == [4.0, 3.0, 2.0, 1.0, 1.0]
    assert history_on_eval_grid([2.5], 40, 40, grid).tolist() == [2.5] * 5


def test_convergence_plot_uses_evaluations_axis(results_dir):
    import matplotlib.pyplot as plt
    from analysis.plots import plot_convergence_curves

    hist = pd.read_csv(results_dir / "convergence_history.csv")
    perf = pd.read_csv(results_dir / "performance_results.csv")
    hist = hist[hist["budget_mode"] == "equal_evaluations"]
    perf = perf[perf["budget_mode"] == "equal_evaluations"]
    path = plot_convergence_curves(hist, results_dir, alpha=0.5, perf_df=perf)
    assert path.exists()
    # fallback without perf data still works (generation axis)
    assert plot_convergence_curves(hist, results_dir, alpha=0.5).exists()
    plt.close("all")


def test_holm_adjust_matches_hand_computation():
    # sorted p = 0.01, 0.03, 0.04 -> x3, x2, x1 = 0.03, 0.06, 0.04 -> running max 0.03, 0.06, 0.06
    assert holm_adjust([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert holm_adjust([0.5, 0.9]).tolist() == pytest.approx([1.0, 1.0])   # capped at 1
    assert holm_adjust([]).size == 0


def test_wilcoxon_tests_flag_pooled_rows_and_apply_holm(results_dir):
    _, w = analyze_results(results_dir)
    assert set(w["test_type"]) == {"per_scope", "pooled_exploratory"}
    pooled = w[w["test_type"] == "pooled_exploratory"]
    assert (pooled["scope"] == "overall").all() and pooled["p_value_holm"].isna().all()
    assert not pooled["significant_holm_0.05"].any()
    per = w[w["test_type"] == "per_scope"]
    assert per["p_value_holm"].notna().all()
    assert (per["p_value_holm"] >= per["p_value"] - 1e-12).all() and (per["p_value_holm"] <= 1).all()
    # Holm can only remove significant results, never add them
    assert not (per["significant_holm_0.05"] & ~per["significant_0.05"]).any()