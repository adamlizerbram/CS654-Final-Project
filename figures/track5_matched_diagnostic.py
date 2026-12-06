"""Plot the measured matched diagnostic. Run: python -m figures.track5_matched_diagnostic."""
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
LABELS = ["DQN\nbaseline", "DQN + zero-shot\nshield (0.50)",
          "DQN + fine-tuned\nshield (0.05)", "DQN + fine-tuned\nshield (0.50)",
          "DQN + fine-tuned\nshield (0.95)"]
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


def bars(ax, values, ylabel, shield_only=False):
    labels = LABELS[1:] if shield_only else LABELS
    colors = COLORS[1:] if shield_only else COLORS
    for i, (value, color) in enumerate(zip(values, colors)):
        ax.bar(i, value, color=color, width=0.7)
        ax.annotate(f"{value:.1f}", (i, value), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(1, ax.get_ylim()[1] * 1.2))


def plot() -> list[Path]:
    rows = load_rows()
    grouped = groups(rows)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    try:
        bars(ax, [100 * mean(int(r["crashed"]) for r in g) for g in grouped], "Collision rate (%)")
        ax.set_title("DQN vs. Laya-Shielded DQN: Collision Rates", fontsize=13)
        fig.text(0.5, 0.02, "30 episodes per configuration · 3 DQN checkpoints × 10 matched seeds (100000–100009)", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.07, 1, 0.97))
        fig.savefig(ROOT / "figures/track5_matched_collisions.png", dpi=200)
    finally:
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    try:
        bars(axes[0, 0], [mean(float(r["avg_speed"]) for r in g) for g in grouped], "Average speed (m/s)")
        bars(axes[0, 1], [mean(float(r["reward"]) for r in g) for g in grouped], "Mean episode reward")
        bars(axes[1, 0], [100 * mean(float(r["override_rate"]) for r in g)
                           for g in grouped[1:]], "Mean episode override rate (%)", shield_only=True)
        bars(axes[1, 1], [sum(int(r["fallbacks"]) for r in g)
                           for g in grouped[1:]], "All-unsafe fallback events", shield_only=True)
        fig.suptitle("Driving Performance and Shield Interventions", fontsize=13)
        fig.text(0.5, 0.01, "3 DQN checkpoints × 10 evaluation seeds (100000–100009)", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 0.94))
        fig.savefig(ROOT / "figures/track5_matched_metrics.png", dpi=200)
    finally:
        plt.close(fig)
    return [ROOT / "figures/track5_matched_collisions.png", ROOT / "figures/track5_matched_metrics.png"]


if __name__ == "__main__":
    plot()
