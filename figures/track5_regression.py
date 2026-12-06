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


def plot() -> list[Path]:
    with SUMMARY.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected = [("dqn", ""), ("shield_finetuned", "0.05"),
                ("shield_finetuned", "0.5"), ("shield_finetuned", "0.95")]
    if [(r["method"], r["threshold"]) for r in rows] != expected:
        raise ValueError("Unexpected regression conditions or order")
    labels = ["DQN\nbaseline", "DQN + fine-tuned\nshield (0.05)",
              "DQN + fine-tuned\nshield (0.50)", "DQN + fine-tuned\nshield (0.95)"]
    colors = ["#4b6b87", "#d98949", "#418f72", "#8a6eb3"]
    metrics = [("collision_rate", "Crash rate (%)", 100),
               ("avg_speed", "Average speed (m/s)", 1),
               ("mean_reward", "Mean episode reward", 1),
               ("mean_override_rate", "Mean override rate (%)", 100)]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    try:
        for ax, (key, title, scale) in zip(axes.flat, metrics):
            selected = list(enumerate(rows))[1:] if key == "mean_override_rate" else list(enumerate(rows))
            for i, (original_index, row) in enumerate(selected):
                value = float(row[key]) * scale
                ax.bar(i, value, color=colors[original_index], width=0.65)
                ax.annotate(f"{value:.1f}", (i, value), xytext=(0, 4),
                            textcoords="offset points", ha="center", fontsize=9)
            ax.set_xticks(range(len(selected)), [labels[j] for j, _ in selected], fontsize=8)
            ax.set_title(title)
            ax.grid(axis="y", alpha=0.25)
            ax.set_axisbelow(True)
            ax.set_ylim(0, max(1, ax.get_ylim()[1] * 1.15))
        fig.suptitle("End-to-End Integration Regression\n5 episodes per configuration · seeds 100000–100004", fontsize=13)
        fig.text(0.5, 0.015, "Trained DQN checkpoint 0 and fine-tuned Laya shield", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.045, 1, 0.92))
        fig.savefig(OUTPUT, dpi=200)
    finally:
        plt.close(fig)
    return [OUTPUT]


if __name__ == "__main__":
    plot()
