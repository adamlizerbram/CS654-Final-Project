"""Regenerate training graphs and combined CSVs, including resumed segments."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def read_csv(path, monitor=False):
    with path.open(newline="") as stream:
        if monitor:
            next(stream)  # SB3 Monitor JSON header
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_run(run_dir):
    run_dir = Path(run_dir)
    episodes, metrics = [], []
    # File mtimes reset on checkout, so order segments by their recorded start time.
    segments = sorted(((json.loads((p / "settings.json").read_text()), p)
                       for p in (run_dir / "logs").glob("segment-*")),
                      key=lambda pair: pair[0]["started_utc"])
    for settings, segment in segments:
        start = settings["starting_step"]
        # A resumed branch supersedes any logged work after its checkpoint.
        episodes = [row for row in episodes if row["total_timesteps"] <= start]
        metrics = [row for row in metrics if int(float(row["time/total_timesteps"])) <= start]
        step = start
        for row in read_csv(segment / "episodes.monitor.csv", monitor=True):
            step += int(row["l"])
            episodes.append({"total_timesteps": step, "episode_reward": float(row["r"]),
                             "episode_length": int(row["l"]), "segment_seconds": float(row["t"])})
        progress = segment / "progress.csv"
        if progress.exists():
            metrics.extend(row for row in read_csv(progress) if row.get("time/total_timesteps"))

    output = ROOT / "figures"
    output.mkdir(parents=True, exist_ok=True)
    write_csv(run_dir / "episodes.csv", episodes,
              ["total_timesteps", "episode_reward", "episode_length", "segment_seconds"])
    fields = sorted({field for row in metrics for field in row})
    if fields:
        write_csv(run_dir / "training_metrics.csv", metrics, fields)

    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    steps = [row["total_timesteps"] for row in episodes]
    for axis, key, title in ((axes[0, 0], "episode_reward", "Training episode reward"),
                              (axes[0, 1], "episode_length", "Training episode length")):
        values = np.asarray([row[key] for row in episodes])
        axis.plot(steps, values, alpha=0.15, linewidth=0.5, label="Each episode")
        window = min(100, len(values))
        if window:
            smoothed = np.convolve(values, np.ones(window) / window, mode="valid")
            axis.plot(steps[window - 1:], smoothed, label=f"{window}-episode mean")
        axis.set_title(title)
        axis.legend()
    for axis, key, title in (
        (axes[1, 0], "train/loss", "DQN loss"),
        (axes[1, 1], "rollout/exploration_rate", "Exploration probability"),
        (axes[2, 0], "train/learning_rate", "Learning rate"),
        (axes[2, 1], "time/fps", "Training steps per second"),
    ):
        points = [(float(row["time/total_timesteps"]), float(row[key]))
                  for row in metrics if row.get(key)]
        if points:
            x, y = zip(*points)
            axis.plot(x, y, linewidth=0.8)
        axis.set_title(title)
    for axis in axes.flat:
        axis.set_xlabel("Environment training steps")
        axis.grid(alpha=0.2)
    fig.suptitle("DQN training diagnostics (exploratory training policy)")
    fig.tight_layout()
    paths = [output / f"{run_dir.name}_training_curves.{ext}" for ext in ("png", "pdf")]
    fig.savefig(paths[0], dpi=180)
    fig.savefig(paths[1])
    plt.close(fig)
    print(f"Saved combined CSVs under {run_dir} and graphs under {output}", flush=True)
    return paths


def plot() -> list[Path]:
    return plot_run(ROOT / "models" / "dqn_3m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    plot_run(parser.parse_args().run_dir)
