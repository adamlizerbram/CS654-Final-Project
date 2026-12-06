# Figures

Every report figure is rebuilt from committed CSVs in `results/`, with no models or GPU:

```bash
python -m figures.make_figures
```

Each module below exposes `plot()`; `make_figures` runs them all, and `tests/test_make_figures.py` fails if one is left out of its list.

| Figure | Script | Data | DQN |
|---|---|---|---|
| `track5_3m_driving_outcomes.png`, `track5_3m_paired_collisions.png`, `track5_3m_interventions.png` | `track5_3m_final.py` | `results/track5_3m_0439697_final_v1_*.csv` | 3M steps |
| `crash_rate_comparison.png`, `distance_and_speed.png`, `threshold_sweep.png` | `benchmark_plots.py` | `results/summary.csv` | 20k steps, seeds 0–4 |
| `track5_matched_collisions.png`, `track5_matched_metrics.png` | `track5_matched_diagnostic.py` | `results/track5_matched_0423d1e_episodes.csv` | 20k steps, seeds 0–2 |
| `track5_regression.png` | `track5_regression.py` | `results/summary_track5_regression.csv` | 20k steps, seed 0 |
| `reliability.png` | `calibration.py` | `results/summary_calibration.csv` | — |

## Figures that need models

These compute their data first, so they are not part of `make_figures`:

```bash
python -m figures.calibration --compute     # scores zero-shot and fine-tuned Laya -> results/summary_calibration.csv
python -m figures.track5_threshold_analysis --finetuned models/final/laya-highway --out-dir results/track5/threshold_analysis
```

## Other files

- `plot_synthetic_crash_speed.py`: plots the synthetic test fixture to check the reporting pipeline; not a result.
- `dqn_3m_training_curves.png/.pdf`: 3M-step DQN training curves, committed without a script or training log.
