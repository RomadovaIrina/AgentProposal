"""Render the two panels used in the proposal from the leave-one-agent-out results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Result key, English and Russian legends, line color, marker.
METHODS = [
    ("random, same real $ as info per $", "random", "случайный отбор", "#8e97a6", "o"),
    ("mid-range (30-70%)", "mid-range (30-70%)", "средняя сложность (30–70%)", "#0b4f8a", "s"),
    ("information p(1-p)", "information p(1-p)", "информативность p(1−p)", "#10131a", "^"),
    ("information per dollar", "information per dollar", "информативность на доллар", "#c1121f", "D"),
    ("cheapest first", "cheapest first", "сначала самые дешёвые", "#1d7a46", "v"),
]


def plot_costs(middle, results, directory):
    directory.mkdir(exist_ok=True)
    x, y = 100 * middle.task_share, 100 * middle.cost_share
    limits = [min(x.min(), y.min()) - 3, max(x.max(), y.max()) + 3]
    style = {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
             "svg.fonttype": "path", "svg.hashsalt": "proposal-ru"}
    with plt.rc_context(style):
        for language in ("en", "ru"):
            fig, (share, ranking) = plt.subplots(1, 2, figsize=(10, 3.9))
            share.scatter(x, y, s=22, color="#0b4f8a")
            share.plot(limits, limits, color="#8e97a6", lw=1, ls="--")
            share.set(xlim=limits, ylim=limits)
            for key, en, ru, color, marker in METHODS:
                series = [row[key] for row in results.values()]
                ranking.plot(
                    [point["real_cost_pct"] for point in series], [point["spearman"] for point in series],
                    marker=marker, color=color, lw=1.5, ms=5, label=ru if language == "ru" else en,
                )
            if language == "ru":
                share.set(xlabel="Задачи средней сложности, % от 500 задач", ylabel="Расходы на них, % от полного прогона")
                share.set_title("Доля расходов выше доли задач\n(одна точка — один агент, SWE-bench Verified)", fontsize=10, loc="left")
                ranking.set(xlabel="Реальные расходы, % от полного прогона", ylabel="Корреляция Спирмена с полным баллом")
                ranking.set_title(f"Точность рейтинга при разных расходах\n(исключение по одному, {len(middle)} запусков mini-SWE-agent)", fontsize=10, loc="left")
            else:
                share.set(xlabel="mid-range tasks, % of the 500 tasks", ylabel="% of the held-out run's real dollars")
                share.set_title("Mid-range tasks cost more than their share\n(one dot per held-out agent, SWE-bench Verified)", fontsize=10, loc="left")
                ranking.set(xlabel="real dollars spent, % of a full run", ylabel="Spearman rho, predicted vs full score")
                ranking.set_title(f"Rank fidelity per real dollar\n(leave-one-agent-out, {len(middle)} mini-SWE-agent runs)", fontsize=10, loc="left")
            ranking.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            if language == "ru":
                fig.savefig(directory / "pilot_cost_ru.svg", metadata={"Date": None})
            else:
                fig.savefig(directory / "pilot_cost.png", dpi=160)
            plt.close(fig)
