"""Estimate run-to-run variation from repeated Terminal-Bench 2.0 trials."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from benchmarks import DATA, predict_full


def load_tbench():
    # In the upstream CSV the rows start with an empty field; the printed header starts with rank.
    columns = ["unused", "rank", "agent", "model", "date", "org", "url",
               "task", "trials", "successes", "rate"]
    frame = pd.read_csv(DATA / "terminal_bench_2_0_tasks.csv", header=0, names=columns)
    frame = frame.loc[frame["trials"] >= 3].copy()
    frame["run"] = frame["rank"].astype(str) + "|" + frame["agent"] + "|" + frame["model"]
    frame["pass_rate"] = frame["successes"] / frame["trials"]
    return frame.pivot_table(index="run", columns="task", values="pass_rate", aggfunc="first").dropna()


def full_run_noise(rates, rng, simulations):
    agents, tasks = rates.shape
    scores = rates.mean(axis=1)
    score_sd = np.sqrt((rates * (1 - rates)).sum(axis=1)) / tasks
    between_runs, against_mean = [], []
    for _ in range(simulations):
        first = (rng.random(rates.shape) < rates).mean(axis=1)
        second = (rng.random(rates.shape) < rates).mean(axis=1)
        between_runs.append(spearmanr(first, second).statistic)
        against_mean.append(spearmanr(first, scores).statistic)

    ranking = np.argsort(-scores)
    higher, lower = ranking[:-1], ranking[1:]
    difference_sd = np.hypot(score_sd[higher], score_sd[lower])
    separated = np.count_nonzero(scores[higher] - scores[lower] > 2 * difference_sd)
    return {
        "agents": agents,
        "tasks": tasks,
        "share_of_agent_task_cells_that_are_not_0_or_1_pct": round(100 * ((rates > 0) & (rates < 1)).mean(), 1),
        "single_run_score_sd_pp_median": round(100 * np.median(score_sd), 2),
        "spearman_two_independent_full_runs": round(np.mean(between_runs), 3),
        "spearman_one_full_run_vs_5trial_mean": round(np.mean(against_mean), 3),
        "adjacent_pairs_separable_by_one_run_each": f"{separated} of {agents - 1}",
    }


def tasks_vs_repeats(rates, rng, simulations):
    agents, tasks = rates.shape
    scores = rates.mean(axis=1)
    results = {}
    for fraction in (0.25, 0.5):
        budget = int(fraction * tasks)
        row = {}
        for repeats in (1, 2, 5):
            n = max(1, budget // repeats)
            errors, correlations = [], []
            for _ in range(simulations):
                selected = rng.choice(tasks, n, replace=False)
                trials = rng.random((repeats, agents, n)) < rates[:, selected]
                estimates = trials.mean(axis=0).mean(axis=1)
                errors.append(np.abs(estimates - scores).mean())
                correlations.append(spearmanr(estimates, scores).statistic)
            row[f"{n} tasks x {repeats} runs"] = {
                "mae_pp": round(100 * np.mean(errors), 2),
                "spearman": round(np.mean(correlations), 3),
            }
        results[f"{budget} trials"] = row
    return results


def subset_vs_full(rates, rng, fraction=0.3, simulations=60):
    agents, tasks = rates.shape
    n = int(fraction * tasks)
    scores = rates.mean(axis=1)
    mid_range = "mid-range (30-70%)"
    full = "full single run"
    metrics = {name: [] for name in ("random", mid_range, full)}
    for _ in range(simulations):
        outcomes = (rng.random(rates.shape) < rates).astype(float)
        predictions = {name: [] for name in metrics}
        for agent in range(agents):
            training = np.arange(agents) != agent
            history = rates[training].mean(axis=0)
            middle = np.flatnonzero((history >= 0.3) & (history <= 0.7))
            selected = rng.permutation(middle)[:n]
            random = rng.choice(tasks, n, replace=False)
            for name, subset in ((mid_range, selected), ("random", random)):
                prediction = predict_full(outcomes[training], scores[training], outcomes[agent], subset)
                predictions[name].append(prediction)
            predictions[full].append(outcomes[agent].mean())
        for name, values in predictions.items():
            correlation = spearmanr(values, scores).statistic
            error = 100 * np.abs(np.asarray(values) - scores).mean()
            metrics[name].append((correlation, error))

    results = {}
    for name, values in metrics.items():
        correlation, error = np.mean(values, axis=0).round(3)
        results[name] = {"spearman": correlation, "mae_pp": error}
    return results


def run_terminal_bench():
    rates = load_tbench().to_numpy()
    rng = np.random.default_rng(0)
    return {
        "tbench": full_run_noise(rates, rng, 400),
        "B2_tasks_vs_repeats": tasks_vs_repeats(rates, rng, 400),
        "B3_subset_vs_noise_floor_30pct_tasks": subset_vs_full(rates, rng),
    }
