"""Statistical analysis for cloud resource allocation experiments."""

from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon

from experiments.config import RESULTS_DIR


METRICS = [
    "makespan",
    "total_cost",
    "avg_completion_time",
    "avg_waiting_time",
    "cpu_utilization",
    "ram_utilization",
    "runtime",
    "evaluations",
    "unallocated",
    "fitness",
]


def _paired_wilcoxon(x: pd.Series, y: pd.Series) -> tuple[float, float, int, int, int]:
    """Run two-sided paired Wilcoxon signed-rank test on (x - y).

    Returns (statistic, p_value, x_better_count, ties, y_better_count).
    """
    diff = x.to_numpy() - y.to_numpy()
    x_better = int((diff < -1e-12).sum())
    y_better = int((diff > 1e-12).sum())
    ties = int(len(diff) - x_better - y_better)
    non_zero = diff[abs(diff) > 1e-12]
    if len(non_zero) == 0:
        return 0.0, 1.0, x_better, ties, y_better
    stat, p_val = wilcoxon(non_zero, alternative="two-sided")
    return float(stat), float(p_val), x_better, ties, y_better


def compute_wilcoxon_tests(data: pd.DataFrame) -> pd.DataFrame:
    """Compare MA vs GA (and MA vs key baselines) per budget_mode using paired Wilcoxon tests."""
    pairs = [("MA", "GA"), ("MA", "min_time"), ("MA", "least_loaded")]
    test_metrics = ["fitness", "makespan", "total_cost", "runtime", "evaluations"]
    rows = []

    if "budget_mode" not in data.columns:
        data = data.copy()
        data["budget_mode"] = "default"

    for budget_mode, mode_df in data.groupby("budget_mode"):
        indexed = mode_df.set_index(["task_count", "alpha", "seed", "algorithm"])
        available_algs = set(mode_df["algorithm"].unique())

        for alg_a, alg_b in pairs:
            if alg_a not in available_algs or alg_b not in available_algs:
                continue
            for (task_count, alpha), grp in mode_df.groupby(["task_count", "alpha"]):
                sub_a = grp[grp["algorithm"] == alg_a].set_index("seed")
                sub_b = grp[grp["algorithm"] == alg_b].set_index("seed")
                common_seeds = sub_a.index.intersection(sub_b.index)
                if len(common_seeds) == 0:
                    continue
                for metric in test_metrics:
                    if metric not in mode_df.columns:
                        continue
                    stat, p_val, a_wins, ties, b_wins = _paired_wilcoxon(
                        sub_a.loc[common_seeds, metric],
                        sub_b.loc[common_seeds, metric],
                    )
                    rows.append({
                        "budget_mode": budget_mode,
                        "scope": f"N={task_count},alpha={alpha}",
                        "task_count": task_count,
                        "alpha": alpha,
                        "comparison": f"{alg_a}_vs_{alg_b}",
                        "metric": metric,
                        "n_pairs": len(common_seeds),
                        "a_better": a_wins,
                        "ties": ties,
                        "b_better": b_wins,
                        "wilcoxon_stat": stat,
                        "p_value": p_val,
                        "significant_0.05": p_val < 0.05,
                    })

            a_all = indexed.xs(alg_a, level="algorithm")
            b_all = indexed.xs(alg_b, level="algorithm")
            common_idx = a_all.index.intersection(b_all.index)
            if len(common_idx) > 0:
                for metric in test_metrics:
                    if metric not in mode_df.columns:
                        continue
                    stat, p_val, a_wins, ties, b_wins = _paired_wilcoxon(
                        a_all.loc[common_idx, metric],
                        b_all.loc[common_idx, metric],
                    )
                    rows.append({
                        "budget_mode": budget_mode,
                        "scope": "overall",
                        "task_count": "all",
                        "alpha": "all",
                        "comparison": f"{alg_a}_vs_{alg_b}",
                        "metric": metric,
                        "n_pairs": len(common_idx),
                        "a_better": a_wins,
                        "ties": ties,
                        "b_better": b_wins,
                        "wilcoxon_stat": stat,
                        "p_value": p_val,
                        "significant_0.05": p_val < 0.05,
                    })

    return pd.DataFrame(rows)


def analyze_results(results_dir=RESULTS_DIR):
    results_dir = Path(results_dir)

    input_file = results_dir / "performance_results.csv"
    output_file = results_dir / "statistical_summary.csv"
    wilcoxon_file = results_dir / "wilcoxon_tests.csv"

    if not input_file.exists():
        raise FileNotFoundError(
            f"Results file not found: {input_file}. "
            "Run experiments first."
        )

    data = pd.read_csv(input_file)

    required_columns = ["algorithm", "task_count", "alpha", "seed"]
    missing = [col for col in required_columns if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    available_metrics = [
        metric for metric in METRICS if metric in data.columns
    ]
    if not available_metrics:
        raise ValueError("No performance metrics found in CSV.")

    group_cols = (
        ["budget_mode", "task_count", "alpha", "algorithm"]
        if "budget_mode" in data.columns
        else ["task_count", "alpha", "algorithm"]
    )
    summary = (
        data.groupby(group_cols)[available_metrics]
        .agg(["mean", "std", "median"])
        .reset_index()
    )

    summary.columns = [
        "_".join(str(part) for part in col if part)
        if isinstance(col, tuple) else col
        for col in summary.columns
    ]

    results_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_file, index=False)

    wilcoxon_df = compute_wilcoxon_tests(data)
    wilcoxon_df.to_csv(wilcoxon_file, index=False)

    print("Statistical analysis completed successfully!")
    print(f"Summary saved to: {output_file}")
    print(f"Wilcoxon tests saved to: {wilcoxon_file}")
    overall = wilcoxon_df[wilcoxon_df["scope"] == "overall"]
    for mode, grp in overall.groupby("budget_mode"):
        print(f"\nOverall Wilcoxon Signed-Rank Tests ({mode}):")
        print(
            grp[["comparison", "metric", "n_pairs", "a_better", "ties", "b_better", "p_value", "significant_0.05"]]
            .to_string(index=False)
        )

    return summary, wilcoxon_df


if __name__ == "__main__":
    analyze_results()
