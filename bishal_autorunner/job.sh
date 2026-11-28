set -euo pipefail
source_sha=0423d1eaaa186b9cac9b7880d63995f7c60e3885
model_root=/home/jovyan/CS654-Track5-Runner/models/final
runner_root="$PWD"
echo "Runner revision: $(git rev-parse HEAD)"
git fetch origin refs/heads/main
git merge-base --is-ancestor "$source_sha" FETCH_HEAD
test "$(git rev-parse "${source_sha}^{commit}")" = "$source_sha"
printf '%s  %s\n' f6a188ae3383da7b4313384818c78568dc42d5e03d81c06ee55f85a46db703e4 "$model_root/dqn_seed0.zip" | sha256sum -c -
printf '%s  %s\n' 95ea832b40e5719984ca7400ce93e36f26c659dca366d482d4151158542a2607 "$model_root/laya-highway/model.safetensors" | sha256sum -c -
job_dir=$(mktemp -d "${TMPDIR:-/tmp}/track5-regression.XXXXXXXX")
trap 'rm -rf -- "$job_dir"' EXIT
git archive "$source_sha" | tar -x -C "$job_dir"
cd "$job_dir"
echo "Source revision: $source_sha"
export HF_HUB_OFFLINE=1
python - <<'TRACK5_PROBE'
"""Bounded real-model integration regression; run from isolated source checkout."""
import csv
import math
from collections import Counter
from pathlib import Path

from agents.dqn_agent import DQNAgent
from agents.laya_shield import LayaShieldAgent
from eval.evaluate import run_episode, write_results_csv
from eval.metrics import summarize_rows
from eval.results_schema import COLUMNS
from sim.make_env import make_env

MODEL_DIR = Path('/home/jovyan/CS654-Track5-Runner/models/final')
SEEDS = range(100000, 100005)
THRESHOLDS = (0.05, 0.50, 0.95)


def main():
    dqn = DQNAgent(MODEL_DIR / 'dqn_seed0.zip')
    shield = LayaShieldAgent(dqn_path=str(MODEL_DIR / 'dqn_seed0.zip'),
                             laya_model=str(MODEL_DIR / 'laya-highway'), threshold=0.5)
    print('Loaded DQN seed 0 and fine-tuned Laya', flush=True)
    env = make_env()
    rows = []
    fallback_counts = Counter()
    original_score = shield._unsafe_score
    original_act = shield.act
    trace = {'calls': [], 'steps': 0, 'overrides': 0, 'fallbacks': 0}

    def score(env, obs, action):
        value = float(original_score(env, obs, action))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Invalid Laya score')
        trace['calls'].append((action, value))
        return value

    def act(env, obs):
        trace['calls'].clear()
        values = list(shield._q_values(env, obs))
        if len(values) != env.action_space.n or not all(math.isfinite(x) for x in values):
            raise ValueError('Invalid Q-values')
        preferred = max(range(len(values)), key=lambda a: (values[a], -a))
        legal = list(env.unwrapped.action_type.get_available_actions())
        ranked = sorted(legal, key=lambda a: (-values[a], a))
        selected = original_act(env, obs)
        calls = trace['calls']
        if selected not in legal or not env.action_space.contains(selected):
            raise ValueError('Invalid shield action')
        if not calls or [a for a, _ in calls] != ranked[:len(calls)]:
            raise ValueError('Invalid candidate scoring order')
        fallback = len(calls) == len(legal) and all(value > shield.threshold for _, value in calls)
        if fallback:
            expected = min(calls, key=lambda pair: pair[1])[0]
        else:
            if any(value <= shield.threshold for _, value in calls[:-1]) or calls[-1][1] > shield.threshold:
                raise ValueError('Incorrect threshold filtering')
            expected = calls[-1][0]
        if selected != expected or shield.last_override != (selected != preferred):
            raise ValueError('Incorrect selection or override')
        trace['steps'] += 1
        trace['overrides'] += int(shield.last_override)
        trace['fallbacks'] += int(fallback)
        return selected

    shield._unsafe_score = score
    shield.act = act
    try:
        if dqn.model.observation_space != env.observation_space or dqn.model.action_space != env.action_space:
            raise ValueError('Checkpoint and environment spaces differ')
        obs, _ = env.reset(seed=100000)
        base_q, shield_q = dqn.q_values(env, obs), list(shield._q_values(env, obs))
        if len(base_q) != len(shield_q) or any(not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > 1e-5 for a, b in zip(base_q, shield_q)):
            raise ValueError('DQN and shield Q-values disagree')
        preferred = max(range(len(base_q)), key=lambda a: (base_q[a], -a))
        if int(dqn.act(env, obs)) != preferred:
            raise ValueError('DQN action disagrees with Q ranking')
        print(f'Initial DQN Q-values={base_q}; preferred={preferred}', flush=True)
        for seed in SEEDS:
            rows.append(run_episode(dqn, env, seed, method='dqn', model_seed=0))
        for threshold in THRESHOLDS:
            shield.threshold = threshold
            for seed in SEEDS:
                trace.update(steps=0, overrides=0, fallbacks=0)
                row = run_episode(shield, env, seed, method='shield_finetuned', model_seed=0)
                if row['steps'] != trace['steps'] or row['overrides'] != trace['overrides'] or shield.overrides != trace['overrides']:
                    raise ValueError('Episode metrics or reset counters disagree')
                fallback_counts[threshold] += trace['fallbacks']
                rows.append(row)
                print(f"threshold={threshold} seed={seed} steps={row['steps']} crashes={row['crashed']} overrides={row['overrides']} fallbacks={trace['fallbacks']}", flush=True)
        expected = {(method, threshold, seed) for method, threshold in [('dqn', ''), *[('shield_finetuned', t) for t in THRESHOLDS]] for seed in SEEDS}
        keys = [(r['method'], r['threshold'], r['env_seed']) for r in rows]
        if len(rows) != 20 or len(set(keys)) != 20 or set(keys) != expected:
            raise ValueError('Missing or duplicate episode keys')
        for row in rows:
            if list(row) != COLUMNS or row['crashed'] not in (0, 1) or not 0 < row['steps'] <= 30:
                raise ValueError('Invalid evaluation schema or episode length')
        out = Path('results/track5/regression')
        out.mkdir(parents=True, exist_ok=False)
        write_results_csv(rows, out / 'episodes.csv')
        summary = summarize_rows(rows)
        fields = ['method', 'threshold', 'episode_count', 'collision_count', 'collision_rate', 'avg_speed', 'mean_reward', 'mean_override_rate', 'fallback_events']
        with (out / 'summary.csv').open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for s in summary:
                relevant = [r for r in rows if r['method'] == s['method'] and (str(r['threshold']) if r['threshold'] != '' else '') == s['threshold']]
                entry = dict(method=s['method'], threshold=s['threshold'], episode_count=s['n_episodes'], collision_count=sum(r['crashed'] for r in relevant), collision_rate=s['crash_rate_mean'], avg_speed=s['avg_speed_mean'], mean_reward=s['reward_mean'], mean_override_rate=s['override_rate_mean'], fallback_events=fallback_counts[float(s['threshold'])] if s['threshold'] else '')
                writer.writerow(entry)
                print('SUMMARY', entry, flush=True)
        print('RESULT PASS: 20 unique episodes, schemas and traced shield decisions verified', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
TRACK5_PROBE
for name in episodes.csv summary.csv; do
  destination="$runner_root/bishal_autorunner/status/track5_regression_0423d1e_$name"
  test ! -e "$destination"
  cp "results/track5/regression/$name" "$job_dir/$name"
  mv "$job_dir/$name" "$destination"
  echo "Regression artifact: $destination"
done
