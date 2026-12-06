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

It writes `models/dqn_3m/graphs/training_curves.png` and
`training_curves.pdf`, which reproduce the figures published as
`figures/dqn_3m_training_curves.png` and `.pdf` in PR #13. It also writes
combined `episodes.csv` and `training_metrics.csv` under `models/dqn_3m/`.
No model weights or retraining are needed to generate the graphs.

The reward and episode-length plots show every completed training episode and
a trailing 100-episode mean. These are exploratory training results, not the
deterministic evaluation results in `results/summary_dqn_3m.csv`.
