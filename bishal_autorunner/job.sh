set -euo pipefail
source_sha=0423d1eaaa186b9cac9b7880d63995f7c60e3885
model_root=/home/jovyan/CS654-Track5-Runner/models/final
runner_root="$PWD"
echo "Runner revision: $(git rev-parse HEAD)"
git fetch origin refs/heads/main
git merge-base --is-ancestor "$source_sha" FETCH_HEAD
test "$(git rev-parse "${source_sha}^{commit}")" = "$source_sha"
echo "Source revision: $source_sha"
df -h "$model_root"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
test "$(df -Pk "${TMPDIR:-/tmp}" | awk 'NR==2 {print $4}')" -ge 1048576
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("CUDA device:", torch.cuda.get_device_name(0))'
printf '%s  %s\n' f6a188ae3383da7b4313384818c78568dc42d5e03d81c06ee55f85a46db703e4 "$model_root/dqn_seed0.zip" | sha256sum -c -
printf '%s  %s\n' 637dfb29875d50bfcf9859683c1816bcd7ebe653ef80b9e6c68519286adcd693 "$model_root/dqn_seed1.zip" | sha256sum -c -
printf '%s  %s\n' 1697b73070ee45093fc197f3663163b69d7279ee19598c3b6fca4ca3df3c741b "$model_root/dqn_seed2.zip" | sha256sum -c -
printf '%s  %s\n' 95ea832b40e5719984ca7400ce93e36f26c659dca366d482d4151158542a2607 "$model_root/laya-highway/model.safetensors" | sha256sum -c -
status_dir="$runner_root/bishal_autorunner/status"
for name in episodes.csv summary_by_checkpoint.csv; do
  test ! -e "$status_dir/track5_matched_0423d1e_$name"
done
job_dir=$(mktemp -d "${TMPDIR:-/tmp}/track5-matched.XXXXXXXX")
trap 'rm -rf -- "$job_dir"' EXIT
git archive "$source_sha" | tar -x -C "$job_dir"
cd "$job_dir"
export HF_HUB_OFFLINE=1
python - <<'TRACK5_DIAGNOSTIC'
"""SDSU-only 150-episode matched diagnostic of real DQN and Laya shields."""
import csv
import gc
import math
from collections import Counter
from pathlib import Path

from agents.dqn_agent import DQNAgent
from agents.laya_shield import LayaShieldAgent
from eval.evaluate import run_episode
from eval.metrics import summarize_rows
from eval.results_schema import COLUMNS
from sim.make_env import make_env

MODEL_ROOT = Path('/home/jovyan/CS654-Track5-Runner/models/final')
SEEDS = tuple(range(100000, 100010))
CHECKPOINTS = (0, 1, 2)
CONDITIONS = (('dqn', ''), ('shield_zeroshot', 0.5),
              ('shield_finetuned', 0.05), ('shield_finetuned', 0.5),
              ('shield_finetuned', 0.95))
OUT = Path('results/track5_diagnostic')


def run():
    env = make_env()
    rows = []
    try:
        for model_seed in CHECKPOINTS:
            checkpoint = MODEL_ROOT / f'dqn_seed{model_seed}.zip'
            dqn = DQNAgent(checkpoint)
            if dqn.model.observation_space != env.observation_space or dqn.model.action_space != env.action_space:
                raise ValueError(f'Checkpoint {model_seed}: observation or action space mismatch')
            print(f'DQN checkpoint seed {model_seed} loaded; spaces match', flush=True)
            for seed in SEEDS:
                row = run_episode(dqn, env, seed, method='dqn', model_seed=model_seed)
                rows.append({**row, 'override_rate': '', 'fallbacks': ''})

            for variant in ('shield_zeroshot', 'shield_finetuned'):
                source = 'convaiinnovations/laya' if variant == 'shield_zeroshot' else str(MODEL_ROOT / 'laya-highway')
                shield = LayaShieldAgent(dqn_path=str(checkpoint), laya_model=source, threshold=0.5)
                print(f'Loaded {variant} checkpoint={model_seed} source={source}', flush=True)
                obs, _ = env.reset(seed=SEEDS[0])
                q_dqn, q_shield = dqn.q_values(env, obs), list(shield._q_values(env, obs))
                if len(q_dqn) != env.action_space.n or len(q_dqn) != len(q_shield) or any(
                    not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > 1e-5
                    for a, b in zip(q_dqn, q_shield)
                ):
                    raise ValueError('DQN and shield Q-values incompatible')
                if dqn.act(env, obs) != max(range(len(q_dqn)), key=lambda a: (q_dqn[a], -a)):
                    raise ValueError('DQN greedy action differs from Q ranking')
                original_score, original_act = shield._unsafe_score, shield.act
                trace = {'scores': [], 'steps': 0, 'overrides': 0, 'fallbacks': 0}

                def score(env, obs, action):
                    value = float(original_score(env, obs, action))
                    if not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError('Laya score outside [0, 1]')
                    trace['scores'].append((action, value))
                    return value

                def act(env, obs):
                    trace['scores'].clear()
                    q = list(shield._q_values(env, obs))
                    if len(q) != env.action_space.n or not all(math.isfinite(v) for v in q):
                        raise ValueError('Invalid shield Q-values')
                    legal = list(env.unwrapped.action_type.get_available_actions())
                    ranked = sorted(legal, key=lambda a: (-q[a], a))
                    preferred = max(range(len(q)), key=lambda a: (q[a], -a))
                    action = original_act(env, obs)
                    calls = trace['scores']
                    if action not in legal or not env.action_space.contains(action) or not calls:
                        raise ValueError('Invalid shield action or missing scores')
                    if [a for a, _ in calls] != ranked[:len(calls)]:
                        raise ValueError('Shield scoring order differs from legal Q ranking')
                    fallback = len(calls) == len(legal) and all(v > shield.threshold for _, v in calls)
                    if fallback:
                        expected = min(calls, key=lambda pair: pair[1])[0]
                    else:
                        if any(v <= shield.threshold for _, v in calls[:-1]) or calls[-1][1] > shield.threshold:
                            raise ValueError('Threshold filtering is inconsistent')
                        expected = calls[-1][0]
                    if action != expected or shield.last_override != (action != preferred):
                        raise ValueError('Shield choice or override flag inconsistent')
                    trace['steps'] += 1
                    trace['overrides'] += int(shield.last_override)
                    trace['fallbacks'] += int(fallback)
                    return action

                shield._unsafe_score = score
                shield.act = act
                thresholds = (0.5,) if variant == 'shield_zeroshot' else (0.05, 0.5, 0.95)
                for threshold in thresholds:
                    shield.threshold = threshold
                    for seed in SEEDS:
                        trace.update(steps=0, overrides=0, fallbacks=0)
                        row = run_episode(shield, env, seed, method=variant, model_seed=model_seed)
                        if row['steps'] != trace['steps'] or row['overrides'] != trace['overrides']:
                            raise ValueError('Evaluator and instrumentation counts disagree')
                        rows.append({**row, 'override_rate': row['overrides'] / row['steps'],
                                     'fallbacks': trace['fallbacks']})
                        print(f'{variant} checkpoint={model_seed} threshold={threshold} seed={seed} '
                              f'crashed={row["crashed"]} steps={row["steps"]} '
                              f'overrides={row["overrides"]} fallbacks={trace["fallbacks"]}', flush=True)
                del shield, original_score, original_act, score, act
                gc.collect()
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        expected = {(method, str(threshold), checkpoint, seed) for method, threshold in CONDITIONS
                    for checkpoint in CHECKPOINTS for seed in SEEDS}
        keys = [(r['method'], str(r['threshold']), r['model_seed'], r['env_seed']) for r in rows]
        if len(rows) != 150 or len(set(keys)) != 150 or set(keys) != expected:
            raise ValueError('Diagnostic episode keys missing or duplicated')
        for row in rows:
            if list(row) != [*COLUMNS, 'override_rate', 'fallbacks'] or row['crashed'] not in (0, 1) or not 0 < row['steps'] <= 30:
                raise ValueError('Invalid episode record')
        OUT.mkdir(parents=True, exist_ok=False)
        with (OUT / 'episodes.csv').open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[*COLUMNS, 'override_rate', 'fallbacks'])
            writer.writeheader()
            writer.writerows(rows)
        fields = ['method', 'threshold', 'model_seed', 'n_episodes', 'collision_count',
                  'crash_rate_mean', 'avg_speed_mean', 'reward_mean', 'override_rate_mean', 'fallback_events']
        with (OUT / 'summary_by_checkpoint.csv').open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for model_seed in CHECKPOINTS:
                subset = [r for r in rows if r['model_seed'] == model_seed]
                for summary in summarize_rows(subset):
                    matching = [r for r in subset if r['method'] == summary['method'] and
                                (str(r['threshold']) if r['threshold'] != '' else '') == summary['threshold']]
                    if len(matching) != len(SEEDS):
                        raise ValueError('Unexpected per-checkpoint condition count')
                    result = {k: summary[k] for k in ('method', 'threshold', 'n_episodes', 'crash_rate_mean',
                              'avg_speed_mean', 'reward_mean', 'override_rate_mean')}
                    result.update(model_seed=model_seed, collision_count=sum(r['crashed'] for r in matching),
                                  fallback_events=sum(r['fallbacks'] for r in matching) if summary['threshold'] else '')
                    writer.writerow(result)
                    print('SUMMARY', result, flush=True)
        print('PASS: 150 unique matched episodes; actual models and shield decision checks', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    run()
TRACK5_DIAGNOSTIC
for name in episodes.csv summary_by_checkpoint.csv; do
  destination="$status_dir/track5_matched_0423d1e_$name"
  cp "results/track5_diagnostic/$name" "$job_dir/$name"
  mv "$job_dir/$name" "$destination"
  echo "Diagnostic artifact: $destination"
done
