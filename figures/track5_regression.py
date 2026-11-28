"""Plot measured Track 5 regression outcomes from the committed summary CSV.

Run from the repository root: python -m figures.track5_regression
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "results" / "summary_track5_regression.csv"
OUTPUT = ROOT / "figures" / "track5_regression.png"


def main():
    with SUMMARY.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected = [("dqn", ""), ("shield_finetuned", "0.05"),
                ("shield_finetuned", "0.5"), ("shield_finetuned", "0.95")]
    if [(r["method"], r["threshold"]) for r in rows] != expected:
        raise ValueError("Unexpected regression conditions or order")
    labels = ["DQN", "Shield\n0.05", "Shield\n0.50", "Shield\n0.95"]
    colors = ["#4b6b87", "#d98949", "#418f72", "#8a6eb3"]
    metrics = [("collision_rate", "Crash rate (%)", 100),
               ("avg_speed", "Average speed (m/s)", 1),
               ("mean_reward", "Mean episode reward", 1),
               ("mean_override_rate", "Mean override rate (%)", 100)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    try:
        for ax, (key, title, scale) in zip(axes.flat, metrics):
            for i, row in enumerate(rows):
                if row[key] == "":
                    ax.text(i, 1, "N/A", ha="center", va="bottom", fontsize=9)
                    continue
                value = float(row[key]) * scale
                ax.bar(i, value, color=colors[i], width=0.65)
                ax.annotate(f"{value:.1f}", (i, value), xytext=(0, 4),
                            textcoords="offset points", ha="center", fontsize=9)
            ax.set_xticks(range(4), labels)
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
            ax.set_ylim(0, max(1, ax.get_ylim()[1] * 1.15))
        fig.suptitle("Real DQN–Laya integration regression\n5 episodes per condition · seeds 100000–100004", fontsize=13)
        fig.text(0.5, 0.015, "Small integration check; not a statistical reproduction of the full benchmark", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.045, 1, 0.92))
        fig.savefig(OUTPUT, dpi=160)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
