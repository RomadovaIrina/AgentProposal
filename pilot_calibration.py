"""What does it cost to calibrate a new agent on 10 or 20 tasks?"""
import json

import numpy as np
from scipy.stats import spearmanr

from benchmarks import ROOT, cost_factors, load_swebench, predict_full, take_within_budget, temporal_split


SEED = 20261207
BUDGET_FRACTION = 0.10
PRICE_DRAWS = 1000
RANKING_DRAWS = 100


def load_runs():
    solved, cost = load_swebench()
    _, early, late = temporal_split(cost.index)
    return (cost.iloc[early].to_numpy(), cost.iloc[late].to_numpy(),
            solved.iloc[early].to_numpy(), solved.iloc[late].to_numpy())


def replay_probes(samples, factors, order, cost, history, answers):
    full_cost = cost.sum(axis=1)
    allowance = BUDGET_FRACTION * full_cost
    observed = cost[:, samples].sum(axis=2)
    scale = observed / factors[samples].sum(axis=1)
    share = 100 * observed / allowance[:, None]
    error = 100 * np.abs(scale * factors.sum() / full_cost[:, None] - 1)

    correlations, spend = [], []
    train_scores = history.mean(axis=1)
    true_scores = answers.mean(axis=1)
    for draw, probe in enumerate(samples[:RANKING_DRAWS]):
        remaining_tasks = order[~np.isin(order, probe)]
        scores = []
        for agent in range(len(cost)):
            # Charge the observed probe cost once. Use only predicted prices for new tasks.
            remaining_budget = allowance[agent] - observed[agent, draw]
            extra = take_within_budget(remaining_tasks, scale[agent, draw] * factors, remaining_budget)
            tasks = np.concatenate((probe, extra))
            scores.append(predict_full(history, train_scores, answers[agent], tasks))
            spend.append(100 * cost[agent, tasks].sum() / full_cost[agent])
        correlations.append(spearmanr(scores, true_scores).statistic)

    return {
        "median_probe_share_of_allowance_pct": np.median(share),
        "p90_probe_share_of_allowance_pct": np.percentile(share, 90),
        "median_abs_relative_full_cost_error_pct": np.median(error),
        "median_ranking_spearman": np.median(correlations),
        "median_actual_full_cost_pct": np.median(spend),
    }


def main():
    old_cost, new_cost, old_solved, new_solved = load_runs()
    factors = cost_factors(old_cost)
    pass_rate = old_solved.mean(axis=0)
    order = np.argsort(-pass_rate * (1 - pass_rate) / factors, kind="stable")
    rng = np.random.default_rng(SEED)
    draws = np.array([rng.choice(len(factors), 20, replace=False) for _ in range(PRICE_DRAWS)])

    # Both probe sizes use the same draws: the first 10 tasks are shared.
    results = {
        "seed": SEED, "train_runs": len(old_cost), "test_runs": len(new_cost),
        "tasks": len(factors), "budget_fraction": BUDGET_FRACTION,
        "price_draws": PRICE_DRAWS, "ranking_draws": RANKING_DRAWS,
        "probes": {
            str(n): replay_probes(draws[:, :n], factors, order, new_cost, old_solved, new_solved)
            for n in (10, 20)
        },
    }
    output = json.dumps(results, indent=2)
    (ROOT / "pilot_calibration_results.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
