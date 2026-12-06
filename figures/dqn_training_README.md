# Reproduce the 3M-step DQN training graphs

From the repository root, with the project environment activated:

```bash
python -m figures.dqn_training --run-dir models/dqn_3m
```

The script uses the original training records in
`models/dqn_3m/logs/segment-89adfqw_/`:

- `episodes.monitor.csv`: reward, length, and elapsed time for each completed training episode. The first line is Stable-Baselines3 Monitor metadata.
- `progress.csv`: periodic reward summaries, loss, exploration probability, learning rate, training speed, and step counts.
- `settings.json`: environment configuration, hyperparameters, package versions, and the starting step for this training segment.

It writes `figures/dqn_3m_training_curves.png` and
`figures/dqn_3m_training_curves.pdf`, matching the published filenames
from PR #13. It also writes
combined `episodes.csv` and `training_metrics.csv` under `models/dqn_3m/`.
No model weights or retraining are needed to generate the graphs.

The reward and episode-length plots show every completed training episode and
a trailing 100-episode mean. These are exploratory training results, not the
deterministic evaluation results in `results/summary_dqn_3m.csv`.

## Training script

`agents/train_dqn.py` is the script used to train the model and produce these
logs. To start a new 3M-step run in a separate output directory:

```bash
python -m agents.train_dqn --seed 0 --steps 3000000 --output-dir models/dqn_3m_rerun
```

It writes episode and training metrics CSVs during training, saves the model
and replay buffer every 50,000 steps, and generates graphs when training finishes.
To resume an interrupted run, use the same seed, total step target, and output
directory, with `--resume` pointing to a completed checkpoint directory.
