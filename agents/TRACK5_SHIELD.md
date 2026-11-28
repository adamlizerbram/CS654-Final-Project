# Track 5 safety shield

`agents.laya_shield:LayaShieldAgent` implements `act(env, obs) -> int` and
the evaluator's `threshold`, `overrides`, `last_override`, and `reset()` hooks.
The benchmark constructor accepts `dqn_path`, `laya_model`, and `threshold`.
The default adapters load a Stable-Baselines3 DQN and a Laya model. The safety
shield has been validated with the team's trained DQN checkpoints and both
zero-shot and fine-tuned Laya models on the SDSU JupyterHub cluster. Validation
included real-model inference, end-to-end episode execution, threshold
filtering, override tracking, and fallback behavior.

For tests or integration, inject `q_values(env, obs)`, returning one finite
Q-value per discrete action ID, and `unsafe_score(env, obs, action)`, returning
a finite score in [0, 1]. The default Laya adapter uses the shared
`describe_with_action` and `safety_question` helpers and reads the `noul`
unsafe score. The merged Laya driving agent provides action choices, not a
shield score API.

The shield orders legal actions by descending Q-value, breaking ties by action
ID, then selects the first with score <= threshold. If none pass, it selects
the lowest estimated risk, with Q rank breaking ties. It counts a change from
the DQN's unrestricted preferred action as an override, including when that
action is unavailable. A fallback or override does not prove safety or a
prevented collision. Scores may be uncalibrated; thresholds near 0 and 1 are
useful candidates for later experiments, not established operating points.

Run focused tests from the project root:

```sh
python -m unittest discover -s tests -p 'test_laya_shield.py' -v
```

## Real-model integration regression

On the SDSU JupyterHub cluster, source revision `0423d1eaaa186b9cac9b7880d63995f7c60e3885`
ran Noah's SB3 DQN seed 0 checkpoint with Adam's fine-tuned Laya on the shared
`highway-fast-v0` configuration. The job verified SHA-256 hashes
`f6a188ae3383da7b4313384818c78568dc42d5e03d81c06ee55f85a46db703e4`
for `dqn_seed0.zip` and
`95ea832b40e5719984ca7400ce93e36f26c659dca366d482d4151158542a2607`
for `laya-highway/model.safetensors`. Weights are not committed.

Each condition used the same five held-out seeds `100000–100004`: DQN alone
and the fine-tuned shield at thresholds 0.05, 0.50 and 0.95. The real-model
job checked observation and action spaces, Q-value agreement and ranking,
score validity, legal actions, threshold and fallback decisions, override
flags, episode resets, and the evaluator's schema and unique episode keys.
All 20 episodes completed and the job exited successfully.

| Condition | Crashes / episodes | Avg. speed (m/s) | Mean reward | Mean override rate | Fallback events |
|---|---:|---:|---:|---:|---:|
| DQN | 1 / 5 | 24.0600 | 20.4472 | — | — |
| Shield, 0.05 | 0 / 5 | 23.2868 | 23.6332 | 51.33% | 0 |
| Shield, 0.50 | 0 / 5 | 23.3533 | 23.6864 | 50.67% | 1 |
| Shield, 0.95 | 0 / 5 | 23.3533 | 23.6864 | 50.67% | 1 |

Mean override rate is the mean of episode-level overrides divided by decision
steps, consistent with the shared aggregation for this single DQN seed.
Fallback counts were captured by temporary job instrumentation; they are
not fields in the shared episode schema. An override does not prove that a
crash was prevented.

The measured records are `results/track5_regression_episodes.csv` and
`results/summary_track5_regression.csv`. Rebuild the accompanying figure with
`python -m figures.track5_regression`. This five-episode-per-condition check
is not a statistical reproduction of the larger `results/summary.csv`
benchmark.

## Matched real-model diagnostic

On the SDSU JupyterHub cluster, the same source revision ran 150 episodes using `highway-fast-v0`:
three trained DQN checkpoints (`dqn_seed0.zip`, `dqn_seed1.zip`, and
`dqn_seed2.zip`), each paired with the same ten environment seeds
`100000–100009` in five conditions. These were DQN alone, the zero-shot Laya
shield at 0.50, and the fine-tuned Laya shield at 0.05, 0.50, and 0.95.
The job verified the checkpoint hashes and real-model interfaces, legal
actions, threshold decisions, fallback and override tracking, episode records,
and all 150 unique condition/checkpoint/seed keys. It exited successfully.

| Condition | Collisions / episodes (rate) | Avg. speed (m/s) | Mean reward | Mean override rate | Fallback events |
|---|---:|---:|---:|---:|---:|
| DQN | 13 / 30 (43.3%) | 23.98 | 18.45 | — | — |
| Zero-shot shield, 0.50 | 20 / 30 (66.7%) | 21.65 | 14.18 | 70.5% | 263 |
| Fine-tuned shield, 0.05 | 2 / 30 (6.7%) | 22.67 | 21.93 | 58.9% | 8 |
| Fine-tuned shield, 0.50 | 2 / 30 (6.7%) | 22.83 | 22.01 | 57.2% | 9 |
| Fine-tuned shield, 0.95 | 2 / 30 (6.7%) | 22.86 | 22.09 | 56.7% | 3 |

These rates pool 30 episodes per condition; override rate is the mean of
episode-level rates. The zero-shot condition had more collisions and fallback
events than the fine-tuned conditions in this sample. All three fine-tuned
thresholds had two collisions, with small differences in the other metrics.
Fallbacks are counts from temporary instrumentation, not shared schema fields.
Neither an override nor a fallback establishes that a collision was prevented.

The Laya loader warned that a checkpoint temperature outside its supported
range was clamped for `choice:11+`; confidence from affected entries should
be treated as uncalibrated. These small, matched samples are diagnostic results,
not a statistical reproduction of Manish's separate 7,800-episode benchmark
in `results/summary.csv`. In that benchmark the reported DQN versus fine-tuned
shield crash rates were 31.0% versus 4.2%, with speeds of 23.53 versus
22.67 m/s. Differences in sample size and conditions limit direct comparison.

The measured episode records are `results/track5_matched_0423d1e_episodes.csv`;
the published checkpoint summaries are
`results/summary_track5_matched_0423d1e_by_checkpoint.csv`. Regenerate
`figures/track5_matched_collisions.png` and `figures/track5_matched_metrics.png`
with `python -m figures.track5_matched_diagnostic`. Additional held-out seeds,
traffic settings and uncertainty analysis would be needed for broader claims.
