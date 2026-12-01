set -euo pipefail
source_sha=0439697aa1f2d2069051db49cbee8c36368f7c18
root=/home/jovyan/CS654-Track5-Runner/models/final
status_dir="$PWD/bishal_autorunner/status"
printf '%s  %s\n' 190e993bdae69c288b6ca5a005607562fb1cc0fb8c86b3d3a62295686d82818e "$root/dqn_3m/dqn_seed0.zip" | sha256sum -c -
printf '%s  %s\n' 95ea832b40e5719984ca7400ce93e36f26c659dca366d482d4151158542a2607 "$root/laya-highway/model.safetensors" | sha256sum -c -
git fetch origin refs/heads/main
git merge-base --is-ancestor "$source_sha" FETCH_HEAD
test "$(git rev-parse "${source_sha}^{commit}")" = "$source_sha"
echo "Source revision: $source_sha"
target="$status_dir/track5_3m_0439697_smoke_episode.csv"
test ! -e "$target"
job_dir=$(mktemp -d "${TMPDIR:-/tmp}/track5-3m-smoke.XXXXXXXX")
trap 'rm -rf -- "$job_dir"' EXIT
git archive "$source_sha" | tar -x -C "$job_dir"
cd "$job_dir"
export HF_HUB_OFFLINE=1
python - <<'TRACK5_SMOKE'
"""One real-model shield episode, with decision validation and bounded tracing."""
import csv
import math
from pathlib import Path
from agents.dqn_agent import DQNAgent
from agents.laya_shield import LayaShieldAgent
from eval.evaluate import run_episode
from eval.results_schema import COLUMNS
from sim.make_env import make_env

root = Path('/home/jovyan/CS654-Track5-Runner/models/final')
dqn_path = root / 'dqn_3m/dqn_seed0.zip'
env = make_env()
try:
    dqn = DQNAgent(dqn_path)
    if dqn.model.observation_space != env.observation_space or dqn.model.action_space != env.action_space:
        raise ValueError('DQN observation or action space mismatch')
    shield = LayaShieldAgent(dqn_path=str(dqn_path), laya_model=str(root / 'laya-highway'), threshold=0.5)
    original_score, original_act = shield._unsafe_score, shield.act
    trace = {'scores': [], 'steps': 0, 'overrides': 0, 'fallbacks': 0}
    def score(env, obs, action):
        value = float(original_score(env, obs, action))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Invalid unsafe score')
        trace['scores'].append((action, value))
        return value
    def act(env, obs):
        trace['scores'].clear()
        q = list(dqn.q_values(env, obs))
        other = list(shield._q_values(env, obs))
        if len(q) != env.action_space.n or len(q) != len(other) or any(not math.isfinite(x) for x in q + other) or any(abs(a-b) > 1e-5 for a,b in zip(q,other)):
            raise ValueError('Incompatible DQN Q-values')
        legal = list(env.unwrapped.action_type.get_available_actions())
        ranked = sorted(legal, key=lambda a: (-q[a], a))
        preferred = max(range(len(q)), key=lambda a: (q[a], -a))
        if dqn.act(env, obs) != preferred:
            raise ValueError('DQN prediction differs from Q ranking')
        action = original_act(env, obs)
        calls = trace['scores']
        if not calls or action not in legal or not env.action_space.contains(action) or [a for a,_ in calls] != ranked[:len(calls)]:
            raise ValueError('Invalid selected action or scoring order')
        fallback = len(calls) == len(legal) and all(v > shield.threshold for _,v in calls)
        expected = min(calls, key=lambda pair: pair[1])[0] if fallback else calls[-1][0]
        if not fallback and (any(v <= shield.threshold for _,v in calls[:-1]) or calls[-1][1] > shield.threshold):
            raise ValueError('Threshold filtering mismatch')
        if action != expected or shield.last_override != (action != preferred):
            raise ValueError('Shield decision or override mismatch')
        trace['steps'] += 1
        trace['overrides'] += int(shield.last_override)
        trace['fallbacks'] += int(fallback)
        if trace['steps'] <= 3:
            print(f"step={trace['steps']} q={q} scores={calls} threshold=0.5 preferred={preferred} selected={action} override={shield.last_override} fallback={fallback}", flush=True)
        return action
    shield._unsafe_score = score
    shield.act = act
    row = run_episode(shield, env, 100000, method='dqn_3m_laya_finetuned', model_seed=0)
    if list(row) != COLUMNS or row['steps'] != trace['steps'] or row['overrides'] != trace['overrides'] or not 0 < row['steps'] <= 30:
        raise ValueError('Episode metrics or schema mismatch')
    print('EPISODE', row, 'fallback_events', trace['fallbacks'], flush=True)
    with open('track5_3m_smoke_episode.csv', 'x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerow(row)
finally:
    env.close()
TRACK5_SMOKE
python - "$target" <<'TRACK5_PUBLISH'
import os
import shutil
import sys
with open('track5_3m_smoke_episode.csv', 'rb') as src:
    fd = os.open(sys.argv[1], os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'wb') as dst:
        shutil.copyfileobj(src, dst)
print('Published', sys.argv[1])
TRACK5_PUBLISH
