"""Train one DQN baseline checkpoint. Run from the repo root:

    python -m agents.train_dqn --seed 0

Model, optimizer state, replay buffer and metadata are saved every 50,000 steps
under OUTPUT_DIR/checkpoints_seedN/step_XXXXXXXXX. Resume using the same seed
and total step target, with --resume pointing to a completed step directory.
Directories starting with .pending are incomplete and cannot be resumed.

Resume starts a new episode. Simulator and random-generator state are not restored,
so learning continues without reproducing an uninterrupted run exactly.
"""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import tempfile
from time import perf_counter

import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from sim.make_env import load_yaml, make_env


class TrainingCheckpoints(BaseCallback):
    """Publish complete model/buffer pairs only after a rollout is stored."""

    def __init__(self, directory: Path, every: int, target: int, seed: int):
        super().__init__()
        self.directory = directory
        self.every = every
        self.target = target
        self.seed = seed
        self.last_saved = 0

    def _on_training_start(self):
        self.last_saved = self.model.num_timesteps
        self.save()

    def _on_step(self):
        return True

    def save(self):
        steps = self.model.num_timesteps
        destination = self.directory / f"step_{steps:09d}"
        if destination.exists():
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        # An interrupted write leaves a .pending directory, never a resumable one.
        pending = Path(tempfile.mkdtemp(prefix=".pending-", dir=self.directory))
        self.model.save(pending / "model.zip")
        self.model.save_replay_buffer(pending / "replay_buffer.pkl")
        (pending / "training.json").write_text(json.dumps({
            "steps": steps, "target_steps": self.target, "seed": self.seed,
        }))
        pending.rename(destination)
        self.last_saved = steps
        print(f"Checkpoint saved: {destination}", flush=True)

    def _on_rollout_end(self):
        if self.model.num_timesteps - self.last_saved >= self.every:
            self.save()

    def _on_training_end(self):
        self.save()


def main():
    parser = argparse.ArgumentParser(description="Train DQN on the shared highway environment.")
    parser.add_argument("--seed", type=int, choices=load_yaml("seeds.yaml")["dqn_train"], default=0)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--output-dir", type=Path, default=Path("models/final/dqn_20k"))
    parser.add_argument("--checkpoint-every", type=int, default=50_000,
                        help="Save model and replay buffer every N steps (default: 50000).")
    parser.add_argument("--resume", type=Path,
                        help="Resume from a completed checkpoints/step_* directory. --steps is the total target.")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")

    metadata = None
    if args.resume is not None:
        for name in ("model.zip", "replay_buffer.pkl", "training.json"):
            if not (args.resume / name).is_file():
                parser.error(f"Incomplete checkpoint: missing {args.resume / name}")
        metadata = json.loads((args.resume / "training.json").read_text())
        if metadata["seed"] != args.seed or metadata["target_steps"] != args.steps:
            parser.error("Use the checkpoint's original --seed and --steps to preserve its training schedule")
        if metadata["steps"] >= args.steps:
            parser.error("This checkpoint has already reached the requested target")

    checkpoint = args.output_dir / f"dqn_seed{args.seed}.zip"
    if checkpoint.exists():
        parser.error(f"{checkpoint} already exists; use another --output-dir for a rerun")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output_dir / f"checkpoints_seed{args.seed}"
    if args.resume is None and checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        parser.error(f"{checkpoint_dir} already contains checkpoints; use --resume or another --output-dir")

    torch.set_num_threads(1)
    logs = args.output_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    segment = Path(tempfile.mkdtemp(prefix="segment-", dir=logs))
    env = Monitor(make_env(), filename=str(segment / "episodes.monitor.csv"))
    try:
        # Use the HighwayEnv DQN quickstart settings with the team's shared environment.
        if args.resume is not None:
            model = DQN.load(args.resume / "model.zip", env=env, device="cpu")
            model.load_replay_buffer(args.resume / "replay_buffer.pkl")
            if model.num_timesteps != metadata["steps"]:
                parser.error("Checkpoint model and metadata disagree on the step count")
            print(f"Resuming at {model.num_timesteps:,} / {args.steps:,} steps", flush=True)
        else:
            model = DQN(
                "MlpPolicy",
                env,
                policy_kwargs={"net_arch": [256, 256]},
                learning_rate=5e-4,
                buffer_size=15_000,
                learning_starts=200,
                batch_size=32,
                gamma=0.8,
                train_freq=1,
                gradient_steps=1,
                target_update_interval=50,
                seed=args.seed,
                device="cpu",
                verbose=1,
            )
        model.set_logger(configure(str(segment), ["stdout", "csv"]))
        (segment / "settings.json").write_text(json.dumps({
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "seed": args.seed, "target_steps": args.steps,
            "starting_step": model.num_timesteps,
            "checkpoint_every": args.checkpoint_every,
            "resume_from": str(args.resume) if args.resume else None,
            "environment": load_yaml("env.yaml"),
            "versions": {name: version(name) for name in (
                "torch", "stable-baselines3", "gymnasium", "highway-env")},
            "dqn": {name: getattr(model, name) for name in (
                "learning_rate", "buffer_size", "learning_starts", "batch_size",
                "gamma", "gradient_steps", "target_update_interval",
                "exploration_fraction", "exploration_initial_eps", "exploration_final_eps")},
            "network": [256, 256], "device": str(model.device),
            "train_freq": str(model.train_freq),
        }, indent=2))
        print(f"Live episode CSV: {segment / 'episodes.monitor.csv'}", flush=True)
        print(f"Live training metrics CSV: {segment / 'progress.csv'}", flush=True)
        callback = TrainingCheckpoints(checkpoint_dir, args.checkpoint_every, args.steps, args.seed)
        start = perf_counter()
        model.learn(total_timesteps=args.steps - model.num_timesteps,
                    reset_num_timesteps=args.resume is None,
                    callback=callback, log_interval=50)
        elapsed = perf_counter() - start
        model.save(checkpoint)
        print(f"Trained {model.num_timesteps:,} steps in {elapsed:.1f}s. Saved {checkpoint}")
        from figures.dqn_training import plot_run
        try:
            plot_run(args.output_dir)
        except Exception as exc:
            print(f"Model and CSVs saved, but graph creation failed: {exc}. "
                  f"Retry: python -m figures.dqn_training --run-dir {args.output_dir}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
