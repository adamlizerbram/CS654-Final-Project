set -euo pipefail
source_sha=0439697aa1f2d2069051db49cbee8c36368f7c18
root=/home/jovyan/CS654-Track5-Runner/models/final
status_dir="$PWD/bishal_autorunner/status"
prefix=track5_3m_0439697_final_v1
for name in episodes shield_events summary; do test ! -e "$status_dir/${prefix}_${name}.csv"; done
printf '%s  %s\n' 190e993bdae69c288b6ca5a005607562fb1cc0fb8c86b3d3a62295686d82818e "$root/dqn_3m/dqn_seed0.zip" | sha256sum -c -
printf '%s  %s\n' 95ea832b40e5719984ca7400ce93e36f26c659dca366d482d4151158542a2607 "$root/laya-highway/model.safetensors" | sha256sum -c -
printf 'Runner revision: '; git rev-parse HEAD
git fetch origin refs/heads/main
git merge-base --is-ancestor "$source_sha" FETCH_HEAD
test "$(git rev-parse "${source_sha}^{commit}")" = "$source_sha"
echo "Source revision: $source_sha"
df -h "$root" "${TMPDIR:-/tmp}"
test "$(df -Pk "${TMPDIR:-/tmp}" | awk 'NR==2 {print $4}')" -ge 2097152
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
job_dir=$(mktemp -d "${TMPDIR:-/tmp}/track5-3m-final.XXXXXXXX")
trap 'rm -rf -- "$job_dir"' EXIT
git archive "$source_sha" | tar -x -C "$job_dir"
cd "$job_dir"
python - <<'TRACK5_PROVENANCE'
import hashlib
import importlib.metadata
import os
from pathlib import Path
import torch
from huggingface_hub import scan_cache_dir
for pkg in ('torch', 'stable-baselines3', 'gymnasium', 'highway-env', 'laya', 'huggingface-hub'):
    try:
        print('VERSION', pkg, importlib.metadata.version(pkg), flush=True)
    except importlib.metadata.PackageNotFoundError:
        print('VERSION', pkg, 'unavailable', flush=True)
if not torch.cuda.is_available():
    raise RuntimeError('CUDA unavailable')
free, total = torch.cuda.mem_get_info(0)
print('CUDA', torch.cuda.get_device_name(0), 'free_bytes', free, 'total_bytes', total, flush=True)
if free <= 0:
    raise RuntimeError('No CUDA memory available')
revision = 'e333cb7c823cd1787276228260f56d02fbf5180b'
repos = [r for r in scan_cache_dir().repos if r.repo_id == 'convaiinnovations/laya' and r.repo_type == 'model']
if len(repos) != 1:
    raise RuntimeError('Zero-shot cached repository unavailable')
snapshots = [s for s in repos[0].revisions if s.commit_hash == revision]
if len(snapshots) != 1:
    raise RuntimeError('Pinned zero-shot cache revision unavailable')
path = Path(snapshots[0].snapshot_path).resolve()
expected = {
    'encoder/config.json': 'bf3ab80598fdccf414855a2ce80f22859e4492d06ca8a62ddd1cfb63972f8979',
    'model.safetensors': '891102d372688fc2a094dac56a384bc537b87c63f21f9f3dac0be2b7cbc8d86c',
    'rl_agent_config.json': 'ae287b56bbcf5f8c4f4541ae9dfd00c914c4c48b940b8398c3058af37ba92bbd',
    'tokenizer/tokenizer.json': '6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0cdec3c08d30',
    'tokenizer/tokenizer_config.json': '50044de60daaa73df97d262e15a40d4faf0160e7d742df64b377877a1320dd12',
}
print('Zero-shot repo: convaiinnovations/laya; snapshot revision:', revision, flush=True)
for name, expected_hash in expected.items():
    with (path / name).open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != expected_hash:
        raise ValueError(f'Zero-shot cached file hash mismatch: {name}')
    print('ZERO-SHOT SHA256', name, digest, flush=True)
Path('zero_snapshot_path.txt').write_text(str(path), encoding='utf-8')
TRACK5_PROVENANCE
export TRACK5_ZERO_SNAPSHOT="$(cat zero_snapshot_path.txt)"
python - <<'TRACK5_ZERO_SMOKE'
import gc
import math
import os
import torch
from agents.laya_shield import LayaShieldAgent
from sim.make_env import make_env
env = make_env()
try:
    obs, _ = env.reset(seed=100000)
    legal = list(env.unwrapped.action_type.get_available_actions())
    if not legal:
        raise ValueError('Zero-shot precheck: no legal action')
    shield = LayaShieldAgent(laya_model=os.environ['TRACK5_ZERO_SNAPSHOT'], threshold=0.5,
                             q_values=lambda env, obs: [0.0] * env.action_space.n)
    action = min(legal)
    score = float(shield._unsafe_score(env, obs, action))
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError('Zero-shot precheck: invalid unsafe score')
    print(f'ZERO-SHOT PRECHECK PASS seed=100000 action={action} unsafe_score={score} predictions=1', flush=True)
    del shield
finally:
    env.close()
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
TRACK5_ZERO_SMOKE
python - <<'TRACK5_EVALUATION'
"""Run the approved 500-episode matched evaluation using shared project code."""
import csv
import gc
import math
import os
from collections import Counter
from pathlib import Path

from agents.dqn_agent import DQNAgent
from agents.laya_shield import LayaShieldAgent
from eval.evaluate import run_episode
from eval.metrics import SUMMARY_COLUMNS, summarize_rows
from eval.results_schema import COLUMNS
from sim.make_env import make_env

MODEL_ROOT = Path('/home/jovyan/CS654-Track5-Runner/models/final')
SEEDS = tuple(range(100000, 100100))
CONDITIONS = (('dqn_3m', ''), ('shield_zeroshot', '0.5'),
              ('shield_finetuned', '0.05'), ('shield_finetuned', '0.5'),
              ('shield_finetuned', '0.95'))
INSTRUMENT_COLUMNS = ['method', 'model_seed', 'env_seed', 'threshold',
                      'shield_decisions', 'fallbacks', 'inference_calls']


class ShieldTrace:
    """Observe the actual shield; check its decisions without model re-scoring."""
    def __init__(self, shield):
        self.shield = shield
        self.original_act = shield.act
        self.original_score = shield._unsafe_score
        self.scores = []
        self.reset_counts()
        shield._unsafe_score = self.score
        shield.act = self.act

    def reset_counts(self):
        self.decisions = self.overrides = self.fallbacks = self.calls = 0

    def score(self, env, obs, action):
        value = float(self.original_score(env, obs, action))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Unsafe score is not finite in [0, 1]')
        self.scores.append((action, value))
        self.calls += 1
        return value

    def act(self, env, obs):
        self.scores.clear()
        q = [float(x) for x in self.shield._q_values(env, obs)]
        if len(q) != env.action_space.n or not all(math.isfinite(v) for v in q):
            raise ValueError('Invalid shield Q-values')
        legal = list(env.unwrapped.action_type.get_available_actions())
        if not legal:
            raise ValueError('No legal actions')
        ranked = sorted(legal, key=lambda action: (-q[action], action))
        preferred = max(range(len(q)), key=lambda action: (q[action], -action))
        selected = self.original_act(env, obs)
        if selected not in legal or not env.action_space.contains(selected) or not self.scores:
            raise ValueError('Invalid selected action or missing scores')
        if [action for action, _ in self.scores] != ranked[:len(self.scores)]:
            raise ValueError('Candidate scoring order differs from Q ranking')
        fallback = len(self.scores) == len(legal) and all(
            score > self.shield.threshold for _, score in self.scores)
        if fallback:
            expected = min(self.scores, key=lambda pair: pair[1])[0]
        else:
            if any(score <= self.shield.threshold for _, score in self.scores[:-1]) or self.scores[-1][1] > self.shield.threshold:
                raise ValueError('Inclusive threshold filtering mismatch')
            expected = self.scores[-1][0]
        if selected != expected or self.shield.last_override != (selected != preferred):
            raise ValueError('Fallback, action, or override mismatch')
        self.decisions += 1
        self.overrides += int(self.shield.last_override)
        self.fallbacks += int(fallback)
        return selected

    def detach(self):
        self.shield.act = self.original_act
        self.shield._unsafe_score = self.original_score


def condition_key(row):
    threshold = '' if row['threshold'] == '' else f"{float(row['threshold']):g}"
    return row['method'], threshold, int(row['env_seed'])


def validate(rows, traces):
    expected = {(method, threshold, seed) for method, threshold in CONDITIONS for seed in SEEDS}
    keys = [condition_key(row) for row in rows]
    if len(keys) != 500 or len(set(keys)) != 500 or set(keys) != expected:
        raise ValueError('Missing or duplicate episode keys')
    trace_keys = [condition_key(row) for row in traces]
    if len(trace_keys) != 400 or set(trace_keys) != {key for key in expected if key[0] != 'dqn_3m'}:
        raise ValueError('Missing or duplicate instrumentation keys')
    for row in rows:
        if list(row) != COLUMNS or row['crashed'] not in (0, 1) or not 0 < row['steps'] <= 30:
            raise ValueError('Invalid episode schema or outcome')
        if not all(math.isfinite(float(row[k])) for k in ('avg_speed', 'distance', 'reward')):
            raise ValueError('Non-finite episode metrics')
    if sum(row['inference_calls'] for row in traces) > 60000:
        raise ValueError('Inference count exceeds approved upper bound')
    summaries = summarize_rows(rows)
    for summary in summaries:
        subset = [r for r in rows if condition_key(r)[:2] == (summary['method'], summary['threshold'])]
        if len(subset) != 100 or summary['n_episodes'] != 100:
            raise ValueError('Unexpected summary condition count')
        for field, values in [('crash_rate_mean', [r['crashed'] for r in subset]),
                              ('avg_speed_mean', [r['avg_speed'] for r in subset]),
                              ('reward_mean', [r['reward'] for r in subset])]:
            if abs(summary[field] - sum(values) / len(values)) > 0.000051:
                raise ValueError('Summary disagrees with episode records')
        if summary['threshold']:
            rates = [r['overrides'] / r['steps'] for r in subset]
            if abs(summary['override_rate_mean'] - sum(rates) / len(rates)) > 0.000051:
                raise ValueError('Override summary mismatch')
    if len(summaries) != 5:
        raise ValueError('Expected five summary rows')
    return summaries


def write_csv(path, columns, rows):
    with path.open('x', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    import torch
    model_path = MODEL_ROOT / 'dqn_3m/dqn_seed0.zip'
    rows, traces = [], []
    env = make_env()
    try:
        dqn = DQNAgent(model_path)
        if dqn.model.observation_space != env.observation_space or dqn.model.action_space != env.action_space:
            raise ValueError('DQN/environment observation or action space mismatch')
        print('DQN loaded; observation and action spaces match', flush=True)
        for seed in SEEDS:
            rows.append(run_episode(dqn, env, seed, method='dqn_3m', model_seed=0))
        print('Completed baseline: 100 episodes', flush=True)
        for method, source, thresholds in (
            ('shield_zeroshot', os.environ['TRACK5_ZERO_SNAPSHOT'], (0.5,)),
            ('shield_finetuned', str(MODEL_ROOT / 'laya-highway'), (0.05, 0.5, 0.95)),
        ):
            shield = LayaShieldAgent(dqn_path=str(model_path), laya_model=source, threshold=0.5)
            trace = ShieldTrace(shield)
            obs, _ = env.reset(seed=SEEDS[0])
            a, b = list(dqn.q_values(env, obs)), list(shield._q_values(env, obs))
            if len(a) != len(b) or len(a) != env.action_space.n or any(not math.isfinite(x) for x in a + b) or any(abs(x-y) > 1e-5 for x, y in zip(a, b)):
                raise ValueError('Shield and DQN Q-values disagree')
            print(f'Loaded {method}; DQN Q-values match', flush=True)
            for threshold in thresholds:
                shield.threshold = threshold
                for seed in SEEDS:
                    trace.reset_counts()
                    row = run_episode(shield, env, seed, method=method, model_seed=0)
                    if row['steps'] != trace.decisions or row['overrides'] != trace.overrides:
                        raise ValueError('Episode reset or override count mismatch')
                    if not trace.decisions <= trace.calls <= 5 * trace.decisions or trace.fallbacks > trace.decisions:
                        raise ValueError('Invalid trace counts')
                    rows.append(row)
                    traces.append(dict(method=method, model_seed=0, env_seed=seed,
                                       threshold=threshold, shield_decisions=trace.decisions,
                                       fallbacks=trace.fallbacks, inference_calls=trace.calls))
                    if (seed - SEEDS[0] + 1) % 10 == 0:
                        print(f'{method} threshold={threshold}: {seed-SEEDS[0]+1}/100 episodes', flush=True)
            trace.detach()
            del trace, shield
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        summary = validate(rows, traces)
        out = Path('track5_3m_results')
        out.mkdir(exist_ok=False)
        write_csv(out / 'episodes.csv', COLUMNS, rows)
        write_csv(out / 'shield_events.csv', INSTRUMENT_COLUMNS, traces)
        write_csv(out / 'summary.csv', SUMMARY_COLUMNS, summary)
        print('PASS: 500 unique episodes, 400 traces, five validated summaries', flush=True)
        print('Total inference calls:', sum(row['inference_calls'] for row in traces), flush=True)
        for item in summary:
            print('SUMMARY', item, flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
TRACK5_EVALUATION
python - "$status_dir" "$prefix" <<'TRACK5_PUBLISH'
import os
import shutil
import sys
from pathlib import Path
status, prefix = Path(sys.argv[1]), sys.argv[2]
for name in ('episodes', 'shield_events', 'summary'):
    dest = status / f'{prefix}_{name}.csv'
    with (Path('track5_3m_results') / f'{name}.csv').open('rb') as src:
        fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        with os.fdopen(fd, 'wb') as out:
            shutil.copyfileobj(src, out)
    print('Published:', dest, flush=True)
TRACK5_PUBLISH
