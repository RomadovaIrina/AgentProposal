"""Replay budgeted task selection on SWE-bench Verified and Terminal-Bench 2.0."""
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from benchmarks import ROOT, cost_factors, load_swebench, predict_full, take_within_budget, temporal_split
from figures import plot_costs
from terminal_bench import run_terminal_bench


BUDGETS = (0.05, 0.1, 0.2, 0.3)
INFO_PER_DOLLAR = "information per dollar"
MATCHED_RANDOM = "random, same real $ as info per $"
METRICS = ("spearman", "kendall", "mae_pp", "real_cost_pct", "n_tasks")


def selection_rules(pass_rate, prices, fraction, rng):
    information = pass_rate * (1 - pass_rate)
    middle = np.flatnonzero((pass_rate >= 0.3) & (pass_rate <= 0.7))
    orders = {
        "random": rng.permutation(len(prices)),
        "mid-range (30-70%)": rng.permutation(middle),
        "information p(1-p)": np.argsort(-information, kind="stable"),
        INFO_PER_DOLLAR: np.argsort(-information / prices, kind="stable"),
        "cheapest first": np.argsort(prices, kind="stable"),
    }
    budget = fraction * prices.sum()
    return {name: take_within_budget(order, prices, budget) for name, order in orders.items()}


def evaluate(solved, cost, training_sets, test_runs):
    """Fit on each run's training set and score it against its withheld full result."""
    full_scores = solved.mean(axis=1)
    truth = full_scores[test_runs]
    full_cost = cost.sum(axis=1)
    history = [(solved[train].mean(axis=0), cost_factors(cost[train])) for train in training_sets]
    results = {}
    predictions = defaultdict(list)

    for fraction in BUDGETS:
        metrics = defaultdict(list)
        for seed in range(20):
            rng = np.random.default_rng(1000 + seed)
            rows = defaultdict(list)
            for run, train, (pass_rate, prices) in zip(test_runs, training_sets, history):
                subsets = selection_rules(pass_rate, prices, fraction, rng)
                # Retrospective comparator: spend up to the method's actual dollar cost.
                actual_budget = cost[run, subsets[INFO_PER_DOLLAR]].sum()
                subsets[MATCHED_RANDOM] = take_within_budget(rng.permutation(len(prices)), cost[run], actual_budget)
                for name, tasks in subsets.items():
                    estimate = predict_full(solved[train], full_scores[train], solved[run], tasks)
                    spent = cost[run, tasks].sum() / full_cost[run]
                    rows[name].append((estimate, spent, len(tasks)))

            for name, values in rows.items():
                scores, spend, count = np.asarray(values).T
                metrics[name].append((
                    spearmanr(scores, truth).statistic, kendalltau(scores, truth).statistic,
                    100 * np.abs(scores - truth).mean(), 100 * spend.mean(), count.mean(),
                ))
                predictions[fraction, name].append(scores)
        results[fraction] = {
            name: dict(zip(METRICS, np.nanmean(values, axis=0).round(3).tolist()))
            for name, values in metrics.items()
        }
    return results, predictions


def bootstrap_gain(predictions, truth, fraction, draws=2000):
    """Paired bootstrap over agents; use one common selection seed in each draw."""
    rng = np.random.default_rng(7)
    method = np.asarray(predictions[fraction, INFO_PER_DOLLAR])
    random = np.asarray(predictions[fraction, MATCHED_RANDOM])
    gains = []
    for _ in range(draws):
        agents = rng.integers(len(truth), size=len(truth))
        seed = rng.integers(len(method))
        expected = truth[agents]
        gains.append(spearmanr(method[seed, agents], expected).statistic
                     - spearmanr(random[seed, agents], expected).statistic)
    low, median, high = np.nanpercentile(gains, [2.5, 50, 97.5]).round(3)
    return {"median": median, "ci95": [low, high]}


def difficulty_bands(solved, cost):
    rows = []
    correlations = []
    for run in range(len(cost)):
        train = np.arange(len(cost)) != run
        pass_rate = solved[train].mean(axis=0)
        masks = {
            "easy": pass_rate >= 0.7,
            "mid": (pass_rate >= 0.3) & (pass_rate <= 0.7),
            "hard": pass_rate < 0.3,
        }
        # The original mid-range filter includes both endpoints; easy also includes 0.7.
        for band, mask in masks.items():
            task_share = mask.mean()
            cost_share = cost[run, mask].sum() / cost[run].sum()
            rows.append((run, band, task_share, cost_share))
        correlations.append(spearmanr(cost_factors(cost[train]), cost[run]).statistic)

    bands = pd.DataFrame(rows, columns=["run", "band", "task_share", "cost_share"])
    means = bands.groupby("band")[["task_share", "cost_share"]].mean()
    shares = {}
    for band, row in means.iterrows():
        shares[band] = {
            "task_share_pct": round(100 * row.task_share, 1),
            "cost_share_pct": round(100 * row.cost_share, 1),
            "cost_per_task_vs_average": round(row.cost_share / row.task_share, 2),
        }
    middle = bands.loc[bands["band"] == "mid"]
    return shares, middle, round(float(np.median(correlations)), 3)


def main():
    outcomes, costs = load_swebench()
    solved, cost = outcomes.to_numpy(), costs.to_numpy()
    scores = solved.mean(axis=1)
    runs = np.arange(len(scores))
    shares, middle, correlation = difficulty_bands(solved, cost)
    loo, loo_predictions = evaluate(solved, cost, [runs[runs != run] for run in runs], runs)
    cutoff, early, late = temporal_split(outcomes.index)
    temporal, temporal_predictions = evaluate(solved, cost, [early] * len(late), late)

    results = {
        "swebench": {
            "agents": len(runs), "tasks": solved.shape[1],
            "score_min": round(scores.min(), 3), "score_max": round(scores.max(), 3),
            "full_run_cost_usd_min_median_max": np.percentile(cost.sum(axis=1), [0, 50, 100]).round(2).tolist(),
        },
        "A1_band_shares": shares,
        "A1_mid_agents_where_cost_share_exceeds_task_share": f"{(middle.cost_share > middle.task_share).sum()} of {len(runs)}",
        "cost_predictability_spearman_median": correlation,
        "A2_loao": loo,
        "A2_loao_spearman_gain_info_per_dollar_minus_matched_random": {
            fraction: bootstrap_gain(loo_predictions, scores, fraction) for fraction in BUDGETS
        },
        "A3_temporal_split": {
            "cut_date": cutoff, "train_agents": len(early), "test_agents": len(late),
            "train_mean_score": round(scores[early].mean(), 3), "test_mean_score": round(scores[late].mean(), 3),
        },
        "A3_temporal": temporal,
        "A3_temporal_spearman_gain_info_per_dollar_minus_matched_random": {
            fraction: bootstrap_gain(temporal_predictions, scores[late], fraction) for fraction in BUDGETS
        },
    }
    results.update(run_terminal_bench())
    plot_costs(middle, loo, ROOT / "figs")
    output = json.dumps(results, indent=1)
    (ROOT / "pilot_results.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
