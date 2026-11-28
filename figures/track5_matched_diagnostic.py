"""Plot the measured SDSU matched diagnostic. Run: python -m figures.track5_matched_diagnostic."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
EPISODES = ROOT / "results/track5_matched_0423d1e_episodes.csv"
CONDITIONS = [("dqn", ""), ("shield_zeroshot", "0.5"),
              ("shield_finetuned", "0.05"), ("shield_finetuned", "0.5"),
              ("shield_finetuned", "0.95")]
LABELS = ["DQN", "Zero-shot\n0.50", "Fine-tuned\n0.05", "Fine-tuned\n0.50", "Fine-tuned\n0.95"]
COLORS = ["#4b6b87", "#c05a43", "#d98949", "#418f72", "#8a6eb3"]


def load_rows():
    with EPISODES.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["method"], r["threshold"], int(r["model_seed"]), int(r["env_seed"])) for r in rows]
    expected = {(m, t, c, s) for m, t in CONDITIONS for c in range(3)
                for s in range(100000, 100010)}
    if len(keys) != 150 or len(set(keys)) != 150 or set(keys) != expected:
        raise ValueError("Expected 150 unique matched diagnostic episodes")
    return rows


def groups(rows):
    return [[r for r in rows if (r["method"], r["threshold"]) == condition]
            for condition in CONDITIONS]


def bars(ax, values, ylabel, suffix=""):
    for i, value in enumerate(values):
        if value is None:
            ax.text(i, 0.02, "N/A", ha="center", transform=ax.get_xaxis_transform())
            continue
        ax.bar(i, value, color=COLORS[i], width=0.7)
        ax.annotate(f"{value:.1f}{suffix}", (i, value), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(5), LABELS, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(1, ax.get_ylim()[1] * 1.2))


def main():
    rows = load_rows()
    grouped = groups(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    try:
        bars(axes[0], [100 * mean(int(r["crashed"]) for r in g) for g in grouped], "Crash rate (%)")
        axes[0].set_title("Overall · 30 episodes per condition")
        for i, g in enumerate(grouped):
            for checkpoint in range(3):
                n = sum(int(r["crashed"]) for r in g if int(r["model_seed"]) == checkpoint)
                axes[1].scatter(i + (checkpoint - 1) * 0.18, n, color=COLORS[i],
                                marker=["o", "s", "^"][checkpoint], s=45,
                                label=f"DQN seed {checkpoint}" if i == 0 else None)
        axes[1].set_xticks(range(5), LABELS, fontsize=8)
        axes[1].set_yticks(range(11))
        axes[1].set_ylabel("Collisions out of 10 matched seeds")
        axes[1].set_title("By DQN checkpoint · matched seeds")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.25)
        fig.suptitle("Track 5 matched diagnostic · 150 real-model episodes", fontsize=13)
        fig.text(0.5, 0.01, "Seeds 100000–100009 · diagnostic, not the 7,800-episode benchmark", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 0.91))
        fig.savefig(ROOT / "figures/track5_matched_collisions.png", dpi=160)
    finally:
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    try:
        bars(axes[0, 0], [mean(float(r["avg_speed"]) for r in g) for g in grouped], "Average speed (m/s)")
        bars(axes[0, 1], [mean(float(r["reward"]) for r in g) for g in grouped], "Mean episode reward")
        bars(axes[1, 0], [None if i == 0 else 100 * mean(float(r["override_rate"]) for r in g)
                           for i, g in enumerate(grouped)], "Mean episode override rate (%)")
        bars(axes[1, 1], [None if i == 0 else sum(int(r["fallbacks"]) for r in g)
                           for i, g in enumerate(grouped)], "All-unsafe fallback events")
        fig.suptitle("Track 5 matched diagnostic · safety and efficiency context", fontsize=13)
        fig.text(0.5, 0.01, "30 episodes per condition · 3 checkpoints × 10 seeds · not the full benchmark", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 0.94))
        fig.savefig(ROOT / "figures/track5_matched_metrics.png", dpi=160)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
