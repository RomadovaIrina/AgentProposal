"""Inputs and estimates shared by the two pilots."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def load_swebench():
    rows = []
    for path in sorted((DATA / "swebench_bash_only").glob("*.pid.json")):
        run = path.name.removesuffix(".pid.json")
        for task, result in json.loads(path.read_text(encoding="utf-8")).items():
            rows.append((run, task, float(bool(result.get("resolved"))), result.get("cost")))

    frame = pd.DataFrame(rows, columns=["run", "task", "solved", "cost"])
    solved = frame.pivot(index="run", columns="task", values="solved")
    cost = frame.pivot(index="run", columns="task", values="cost").astype(float)
    eligible = (
        (cost.notna().mean(axis=1) > 0.98)
        & (cost.sum(axis=1) > 0)
        & (solved.fillna(0).mean(axis=1) > 0.02)
    )
    solved, cost = solved.loc[eligible], cost.loc[eligible]
    complete = solved.notna().all(axis=0) & cost.notna().all(axis=0)
    return solved.loc[:, complete], cost.loc[:, complete]


def temporal_split(run_names):
    dates = run_names.str[:8].astype(int).to_numpy()
    cutoff = int(np.sort(dates)[len(dates) // 2])
    return cutoff, np.flatnonzero(dates < cutoff), np.flatnonzero(dates >= cutoff)


def cost_factors(cost):
    """Average relative price of each task after normalizing each historical run."""
    return (cost / cost.mean(axis=1, keepdims=True)).mean(axis=0)


def take_within_budget(order, prices, budget):
    selected = []
    spent = 0.0
    for task in order:
        if spent + prices[task] <= budget:
            selected.append(task)
            spent += prices[task]
    return np.asarray(selected, dtype=int)


def predict_full(train_solved, train_scores, answers, tasks, alpha=1.0):
    if not len(tasks):
        return float(train_scores.mean())
    model = Ridge(alpha=alpha).fit(train_solved[:, tasks], train_scores)
    score = model.predict(answers[None, tasks]).item()
    return float(np.clip(score, 0, 1))
