"""Generate report figures from committed benchmark and 3M evaluation results.

  python -m figures.benchmark_plots
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_CSV = REPO_ROOT / "results" / "summary.csv"
MATCHED_3M_CSV = REPO_ROOT / "results" / "track5_3m_0439697_final_v1_summary.csv"
PER_ACTION_CSV = REPO_ROOT / "results" / "summary_laya_per_action.csv"
FT_PER_ACTION_CSV = REPO_ROOT / "results" / "summary_laya_finetuned_per_action.csv"
CRASH_RATE_PNG = REPO_ROOT / "figures" / "crash_rate_comparison.png"
DISTANCE_SPEED_PNG = REPO_ROOT / "figures" / "distance_and_speed.png"
THRESHOLD_SWEEP_PNG = REPO_ROOT / "figures" / "threshold_sweep.png"


def _load_summary(csv_path: Path = SUMMARY_CSV) -> list[dict[str, Any]]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(row: dict[str, Any], key: str) -> float:
    return float(row[key])


def _comparison_rows(rows: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any], str]]:
    by_key = {(r["method"], r["threshold"]): r for r in rows}
    specs = [
        ("Laya (Zero-Shot, per_action)", ("laya_zeroshot_per_action", ""), "#ef4444"),
        ("Random Baseline", ("random", ""), "#94a3b8"),
        ("3M DQN + Zero-Shot Shield (0.50)", ("shield_zeroshot", "0.5"), "#f97316"),
        ("Laya (Fine-Tuned)", ("laya_finetuned", ""), "#3b82f6"),
        ("Laya (Fine-Tuned, per_action)", ("laya_finetuned_per_action", ""), "#6366f1"),
        ("3M DQN Alone", ("dqn_3m", ""), "#0ea5e9"),
        ("3M DQN + Fine-Tuned Shield (0.50)", ("shield_finetuned", "0.5"), "#22c55e"),
    ]
    out = []
    for label, key, color in specs:
        if key in by_key:
            out.append((label, by_key[key], color))
    return out


def plot_crash_rate_bars(
    rows: list[dict[str, Any]],
    out_path: Path = CRASH_RATE_PNG,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = _comparison_rows(rows)
    labels = [x[0] for x in items]
    vals = [_f(x[1], "crash_rate_mean") * 100.0 for x in items]
    colors = [x[2] for x in items]

    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=200)
    y_pos = range(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, height=0.62)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Crash Rate (%) — Lower is Safer", fontsize=10)
    ax.set_title("How Often Each Driver Crashes (100 Unseen Highway Scenes)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, v in zip(bars, vals):
        ax.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9.5, fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.5, 0.02, "3M DQN uses one training checkpoint (seed 0).", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_distance_and_speed(
    rows: list[dict[str, Any]],
    out_path: Path = DISTANCE_SPEED_PNG,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = _comparison_rows(rows)
    labels = [x[0] for x in items]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=200, sharey=True)
    y_pos = list(range(len(labels)))

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.set_ylim(len(labels) - 0.5, -0.5)
    ax1.set_xlabel("Average Distance Driven (m) — Farther is Better", fontsize=9.5)
    ax1.set_title("Distance Before Episode Ends", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Average Speed (m/s) — Higher is Faster", fontsize=9.5)
    ax2.set_title("Driving Speed", fontsize=10.5, fontweight="bold")

    for ax, metric, value_format in (
        (ax1, "distance_mean", ".0f"),
        (ax2, "avg_speed_mean", ".1f"),
    ):
        measured = [_f(row, metric) for _, row, _ in items if metric in row]
        limit = max(measured) * 1.18
        ax.set_xlim(0, limit)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)
        for y, (_, row, color) in enumerate(items):
            if metric not in row:
                ax.text(limit * 0.02, y, "Not reported", color="#475569", va="center", fontsize=9)
                continue
            value = _f(row, metric)
            ax.barh(y, value, color=color, height=0.62)
            ax.text(value + limit * 0.02, y, format(value, value_format), va="center", fontsize=9)

    fig.suptitle("Driving Performance Comparison (100 Unseen Highway Scenes)", fontsize=11.5, fontweight="bold")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.5, 0.02, "3M DQN uses one training checkpoint (seed 0).", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_threshold_sweep(
    rows: list[dict[str, Any]],
    out_path: Path = THRESHOLD_SWEEP_PNG,
) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dqn_row = next(r for r in rows if r["method"] == "dqn_3m")

    def _series(method: str) -> tuple[list[float], list[float]]:
        sub = sorted(
            (r for r in rows if r["method"] == method and r["threshold"] != ""),
            key=lambda r: float(r["threshold"]),
        )
        return (
            [float(r["threshold"]) for r in sub],
            [_f(r, "crash_rate_mean") * 100.0 for r in sub],
        )

    zs_t, zs_c = _series("shield_zeroshot")
    ft_t, ft_c = _series("shield_finetuned")

    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)
    ax.scatter(zs_t, zs_c, marker="v", color="#f97316", s=55, label="3M DQN + Zero-Shot Shield")
    ax.scatter(ft_t, ft_c, color="#22c55e", s=55, label="3M DQN + Fine-Tuned Shield")
    baseline = _f(dqn_row, "crash_rate_mean") * 100.0
    ax.axhline(baseline, color="#0ea5e9", linestyle="--", linewidth=1.8, label=f"3M DQN Alone ({baseline:g}%)")

    ax.set_title("3M DQN Crash Rate at Tested Shield Thresholds", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Safety Threshold — lower = stricter shield overrides")
    ax.set_ylabel("Crash Rate (%) — Lower is Safer")
    ax.set_xlim(0, 1)
    thresholds = sorted(set(zs_t + ft_t))
    ax.set_xticks(thresholds, [f"{threshold:.2f}" for threshold in thresholds])
    ax.set_ylim(0, max(zs_c + ft_c + [baseline]) + 10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=9, loc="center right")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.text(0.5, 0.02, "One 3M checkpoint (seed 0), 100 matched scenes per condition.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot() -> Path:
    original_rows = _load_summary()
    matched_rows = _load_summary(MATCHED_3M_CSV)
    comparison_rows = [row for row in original_rows if row["method"] in ("random", "laya_finetuned")]
    comparison_rows += matched_rows
    comparison_rows += _load_summary(PER_ACTION_CSV)
    comparison_rows += _load_summary(FT_PER_ACTION_CSV)
    plot_crash_rate_bars(comparison_rows)
    plot_distance_and_speed(comparison_rows)
    return plot_threshold_sweep(matched_rows)


def main() -> int:
    plot()
    print(f"Wrote {CRASH_RATE_PNG}, {DISTANCE_SPEED_PNG}, and {THRESHOLD_SWEEP_PNG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
