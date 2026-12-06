# Evaluation

Runs any agent on the shared evaluation seeds and writes one CSV row per episode, then aggregates them into summary tables.

| File | Purpose |
|---|---|
| `evaluate.py` | Runs one agent for N episodes; optional videos |
| `run_benchmark.py` | Runs every condition in `configs/benchmark.yaml` (methods × DQN seeds × shield thresholds), resumable |
| `metrics.py` | Episode CSV → summary table: mean and 95% CI across DQN seeds, or across episodes for single-model methods |
| `results_schema.py` | The episode CSV columns every track writes |

## Commands

```bash
python -m eval.evaluate --agent random --episodes 10 --out results/random.csv
python -m eval.evaluate --agent-spec agents.dqn_agent:DQNAgent \
  --agent-kwargs '{"model_path": "models/final/dqn_3m/dqn_seed0.zip"}' --method dqn --model-seed 0
python -m eval.run_benchmark --dry-run          # list every job and whether its checkpoints are present
python -m eval.run_benchmark --skip-existing    # run, resuming from results/raw_episodes.csv
python -m eval.metrics --input results/raw_episodes.csv --out results/summary.csv
```

Add `--video-dir videos/` to record episodes.

## Episode CSV columns

`method, model_seed, env_seed, crashed, steps, avg_speed, distance, reward, threshold, overrides`. `threshold` and `overrides` are blank for unshielded methods.

## Seeds

Evaluation uses seeds 100000–100099 from `configs/seeds.yaml`. They never overlap the DQN training seeds (0–4) or the Laya data seeds (0–299 train, 10000+ validation).

## Shield hooks

The evaluator calls `agent.reset()` at each episode start if it exists, and records `agent.threshold` and `agent.overrides` (or counts `agent.last_override` per step) when present. See [`agents/README.md`](../agents/README.md#safety-shield).
