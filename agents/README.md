# Agents

Everything that picks an action. Every agent implements `act(env, obs) -> int` and a `name` ([base.py](base.py)), so the evaluator in [`eval/`](../eval/README.md) runs any of them.

| File | Purpose |
|---|---|
| `base.py` | The `Agent` interface |
| `train_dqn.py` | Trains one Stable-Baselines3 DQN on the shared env |
| `dqn_agent.py` | Loads a trained DQN; greedy actions and ranked Q-values |
| `laya_agent.py` | Laya as a driving policy: asks the action-choice question each step |
| `laya_shield.py` | DQN proposes, Laya vetoes: the safety shield |

## DQN

```bash
python -m agents.train_dqn --seed 0                                                     # 20k steps -> models/final/dqn_20k/
python -m agents.train_dqn --seed 0 --steps 3000000 --output-dir models/dqn_3m_rerun     # how models/dqn_3m was trained
python -m agents.train_dqn --seed 0 --steps 3000000 --output-dir models/dqn_3m_rerun \
  --resume models/dqn_3m_rerun/checkpoints_seed0/step_000050000                         # resume an interrupted run
```

Settings follow the [highway-env DQN quickstart](https://highway-env.farama.org/quickstart). Training seeds come from `configs/seeds.yaml` (`dqn_train`).

Each run writes into its output directory:

| Path | Contents |
|---|---|
| `dqn_seedN.zip` | Final model |
| `logs/segment-*/` | `episodes.monitor.csv` (every training episode), `progress.csv` (loss, exploration, speed), `settings.json` (env, hyperparameters, versions) |
| `checkpoints_seedN/step_*/` | Model and replay buffer every `--checkpoint-every` steps (default 50,000) |

A resumed run must use the checkpoint's original `--seed` and `--steps`; it starts a new episode, so it does not exactly reproduce an uninterrupted run. When training ends, the script draws the training curves (see [figures/README.md](../figures/README.md)).

The 3M-step run is committed in [`models/dqn_3m/`](../models/dqn_3m) (model and logs); see [Checkpoints](../README.md#checkpoints).

## Laya agent

`LayaAgent(model_name, prompt=...)` describes the state as text and returns Laya's top action. `prompt` picks a variant from [`laya_tools/zeroshot_prompts.py`](../laya_tools/zeroshot_prompts.py):

| Prompt | What it adds |
|---|---|
| `baseline` (default) | The fixed state description the fine-tuned model was trained on |
| `rules` | Plain-language driving rules |
| `per_action` | For each option, the gap and collision time in the lane it leads to |

The fine-tuned model expects `baseline`. Compare prompts on validation seeds with `python -m laya_tools.tune_zeroshot_prompts`.

## Safety shield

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

The DQN ranks legal actions by Q-value, and Laya scores the estimated risk of
each candidate in that order. The shield selects the first action with unsafe
score <= threshold; lower thresholds filter more strictly. Ties in Q-value are
broken by action ID. If none pass, the shield selects
the lowest estimated risk, with Q rank breaking ties. It counts a change from
the DQN's unrestricted preferred action as an override, including when that
action is unavailable. A fallback or override does not prove safety or a
prevented collision. Scores may be uncalibrated; thresholds near 0 and 1 are
useful candidates for later experiments, not established operating points.

Run focused tests from the project root:

```bash
python -m pytest tests/test_laya_shield.py -v
```

## Shield evaluations

### 3M-step DQN matched evaluation

On the SDSU JupyterHub cluster, source revision
`0439697aa1f2d2069051db49cbee8c36368f7c18` evaluated Noah's 3M-step DQN
(training seed 0) with zero-shot and fine-tuned Laya in the shared
`highway-fast-v0` environment. The job verified SHA-256 hashes
`190e993bdae69c288b6ca5a005607562fb1cc0fb8c86b3d3a62295686d82818e`
for `dqn_3m/dqn_seed0.zip` and
`95ea832b40e5719984ca7400ce93e36f26c659dca366d482d4151158542a2607`
for fine-tuned `model.safetensors`. Zero-shot Laya used cached revision
`e333cb7c823cd1787276228260f56d02fbf5180b`, with cached files checked by hash.
The 500 episodes used the same 100 evaluation seeds `100000–100099` for each
configuration. An earlier one-episode integration check verified real-model
loading, compatible observation/action spaces, Q-values, scoring and decisions.

| Configuration | Collisions / episodes | Avg. speed (m/s) | Mean reward | Mean override rate | Fallback events |
|---|---:|---:|---:|---:|---:|
| DQN baseline | 14 / 100 (14%) | 28.89 | 26.46 | — | — |
| DQN + zero-shot shield, 0.50 | 64 / 100 (64%) | 21.74 | 16.22 | 65.83% | 1,147 |
| DQN + fine-tuned shield, 0.05 | 9 / 100 (9%) | 24.67 | 23.73 | 66.59% | 29 |
| DQN + fine-tuned shield, 0.50 | 9 / 100 (9%) | 24.80 | 23.92 | 64.37% | 35 |
| DQN + fine-tuned shield, 0.95 | 9 / 100 (9%) | 24.87 | 23.90 | 64.17% | 28 |

Override rates are means of episode-level ratios; fallback events are totals
from temporary instrumentation. The fine-tuned configurations recorded five
fewer collisions than the baseline in this sample, alongside lower average
speed and reward. The zero-shot shield recorded more collisions and fallback
events. The baseline's 14 collision seeds did not overlap the nine collision
seeds for any fine-tuned threshold: 14 pairs were baseline-only collisions,
nine were shield-only, and 77 had neither outcome. These paired outcomes do
not by themselves establish which individual collisions were prevented.
Although the shield recorded fewer collisions overall, nine matched scenarios
with no DQN-baseline collision had a collision under each shield threshold.
The 0.50 comparison is shown in `figures/track5_3m_paired_collisions.png`.

Each fine-tuned threshold recorded nine collisions, but the collision sets
were not identical: eight seeds were shared by all three; the remaining seed
was 100034 at 0.05, 100057 at 0.50 and 100004 at 0.95. Equal rates therefore
do not imply identical trajectories or intervention behavior. These results
use one trained DQN checkpoint and 100 matched scenarios, distinct from
Manish's 7,800-episode benchmark. The Laya loader warned that an invalid
`choice:11+` temperature was clamped; confidence for affected entries should
be treated as uncalibrated.

The measured files are `results/track5_3m_0439697_final_v1_episodes.csv`,
`results/track5_3m_0439697_final_v1_shield_events.csv`, and
`results/track5_3m_0439697_final_v1_summary.csv`. Rebuild the driving-outcome
and intervention figures with `python -m figures.track5_3m_final`.

### Real-model integration regression (20k-step DQN)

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

### Matched real-model diagnostic (20k-step DQN)

On the SDSU JupyterHub cluster, the same source revision ran 150 episodes using `highway-fast-v0`:
three independently trained DQN checkpoints (training seeds 0, 1 and 2), each
paired with the same ten HighwayEnv seeds `100000–100009` in five driving
configurations: 30 episodes per configuration and 150 total. Matching initial
seeds supports comparison across configurations while varying the trained DQN
policy. The configurations were DQN alone, the zero-shot Laya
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
thresholds had two collisions, both for DQN checkpoint 1 at evaluation seeds
100000 and 100003. Equal collision outcomes do not establish identical
trajectories or equivalent performance: speed, reward, override rates and
fallback counts differ. An override is a selected action different from the
DQN's unrestricted preferred action; a fallback occurs when all legal actions
scored above the threshold and the shield selects the lowest-risk candidate.
Fallbacks are total counts from temporary instrumentation, not shared schema fields.
Neither an override nor a fallback establishes that a collision was prevented.

Thresholds 0.05, 0.50 and 0.95 represent strict, intermediate and permissive
filtering. In a separate small real-model scoring sample, 12 of 14 fine-tuned
unsafe-action scores were at or below 0.05 and two were at or above 0.95.
This concentration near the extremes motivated testing boundary thresholds
and may limit how often intermediate thresholds change decisions; it does not
establish why individual episode outcomes match. The existing
[threshold-acceptance figure](https://github.com/adamlizerbram/CS654-Final-Project/blob/bishal/autorunner/bishal_autorunner/status/track5_9bd061a8a0b1a05b31ca6c76e270518f3b90e88c_threshold_acceptance.png)
shows candidate-action acceptance, not collision rates.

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
