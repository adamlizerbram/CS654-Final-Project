set -euo pipefail
source_sha=0423d1eaaa186b9cac9b7880d63995f7c60e3885
model_root=/home/jovyan/CS654-Track5-Runner/models/final
echo "Runner revision: $(git rev-parse HEAD)"
git fetch origin refs/heads/main
git merge-base --is-ancestor "$source_sha" FETCH_HEAD
test "$(git rev-parse "${source_sha}^{commit}")" = "$source_sha"
mkdir -p "$model_root"
test -f "$model_root/laya-highway/model.safetensors"
printf '%s  %s\n' 95ea832b40e5719984ca7400ce93e36f26c659dca366d482d4151158542a2607 "$model_root/laya-highway/model.safetensors" | sha256sum -c -
if [ ! -f "$model_root/dqn_seed0.zip" ]; then
  python -c 'from huggingface_hub import hf_hub_download; hf_hub_download(repo_id="adamlizerbram/cs654-final-project", filename="dqn_seed0.zip", revision="59bb874f066003a7602f8c85e8b0e82b2af8027d", local_dir="/home/jovyan/CS654-Track5-Runner/models/final")'
fi
printf '%s  %s\n' f6a188ae3383da7b4313384818c78568dc42d5e03d81c06ee55f85a46db703e4 "$model_root/dqn_seed0.zip" | sha256sum -c -
job_dir=$(mktemp -d "${TMPDIR:-/tmp}/track5-integration.XXXXXXXX")
trap 'rm -rf -- "$job_dir"' EXIT
git archive "$source_sha" | tar -x -C "$job_dir"
cd "$job_dir"
echo "Source revision: $source_sha"
export HF_HUB_OFFLINE=1
python - <<'TRACK5_PROBE'
"""One real DQN/Laya shield episode on SDSU; results are a smoke test."""
import math
from pathlib import Path

from agents.dqn_agent import DQNAgent
from agents.laya_shield import LayaShieldAgent
from eval.evaluate import run_episode
from laya_tools.highway_to_laya import ACTIONS
from sim.make_env import make_env

DQN_PATH = "/home/jovyan/CS654-Track5-Runner/models/final/dqn_seed0.zip"
LAYA_PATH = "/home/jovyan/CS654-Track5-Runner/models/final/laya-highway"
SEED = 100000
THRESHOLD = 0.5


def main():
    print(f"DQN checkpoint: {DQN_PATH}; fine-tuned Laya: {LAYA_PATH}", flush=True)
    if not Path(DQN_PATH).is_file() or not Path(LAYA_PATH).is_dir():
        raise FileNotFoundError("Required checkpoint missing")
    env = make_env()
    try:
        obs, _ = env.reset(seed=SEED)
        dqn = DQNAgent(DQN_PATH)
        print("DQN loaded", flush=True)
        if dqn.model.observation_space != env.observation_space:
            raise ValueError("DQN checkpoint and environment observation spaces differ")
        if dqn.model.action_space != env.action_space:
            raise ValueError("DQN checkpoint and environment action spaces differ")
        shield = LayaShieldAgent(dqn_path=DQN_PATH, laya_model=LAYA_PATH, threshold=THRESHOLD)
        print("Fine-tuned Laya and shield loaded; observation/action spaces match", flush=True)
        q = dqn.q_values(env, obs)
        actual = list(shield._q_values(env, obs))
        if len(q) != env.action_space.n or any(not math.isfinite(x) for x in q):
            raise ValueError("DQN returned invalid Q-values")
        if len(q) != len(actual) or any(abs(a-b) > 1e-5 for a, b in zip(q, actual)):
            raise ValueError("DQN agent and shield Q-values disagree")
        ranked = sorted(range(len(q)), key=lambda action: (-q[action], action))
        greedy = dqn.act(env, obs)
        if greedy != ranked[0]:
            raise ValueError("DQN greedy action disagrees with Q ranking")
        print("Q ranking:", [(a, ACTIONS[a], round(q[a], 6)) for a in ranked], flush=True)

        # Observe the production adapter's calls; never replace its scoring.
        original_score = shield._unsafe_score
        original_act = shield.act
        counters = {"decisions": 0, "overrides": 0, "fallbacks": 0}
        calls = []

        def capture_score(env, obs, action):
            value = float(original_score(env, obs, action))
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid Laya unsafe score")
            calls.append((action, value))
            return value

        shield._unsafe_score = capture_score

        def traced_act(env, obs):
            calls.clear()
            legal = list(env.unwrapped.action_type.get_available_actions())
            current_q = list(shield._q_values(env, obs))
            preferred = max(range(len(current_q)), key=lambda a: (current_q[a], -a))
            legal_rank = sorted(legal, key=lambda a: (-current_q[a], a))
            chosen = original_act(env, obs)
            if chosen not in legal or not env.action_space.contains(chosen):
                raise ValueError("Shield chose an invalid or unavailable action")
            if [a for a, _ in calls] != legal_rank[:len(calls)]:
                raise ValueError("Shield did not score actions in legal Q-value order")
            fallback = len(calls) == len(legal) and all(score > THRESHOLD for _, score in calls)
            expected = min(calls, key=lambda item: item[1])[0] if fallback else calls[-1][0]
            if chosen != expected or (not fallback and calls[-1][1] > THRESHOLD):
                raise ValueError("Shield threshold or fallback selection disagrees with scored candidates")
            if shield.last_override != (chosen != preferred):
                raise ValueError("Shield override flag disagrees with preferred action")
            counters["decisions"] += 1
            counters["overrides"] += int(shield.last_override)
            counters["fallbacks"] += int(fallback)
            if counters["decisions"] <= 5 or fallback:
                print(f"decision={counters['decisions']} legal={legal} "
                      f"scored={[(ACTIONS[a], round(s, 6)) for a, s in calls]} "
                      f"selected={chosen}({ACTIONS[chosen]}) override={shield.last_override} "
                      f"fallback={fallback}", flush=True)
            return chosen

        shield.act = traced_act
        print(f"Initial preferred={greedy}({ACTIONS[greedy]}) threshold={THRESHOLD}", flush=True)
        shield.act(env, obs)
        # The harness resets the shield; clear independent instrumentation too.
        counters.update(decisions=0, overrides=0, fallbacks=0)
        row = run_episode(shield, env, SEED, method="shield_finetuned", model_seed=0)
        if row["steps"] != counters["decisions"] or row["overrides"] != counters["overrides"]:
            raise ValueError("Evaluator counters disagree with traced decisions")
        print(f"EVALUATION ROW: {row}", flush=True)
        print(f"EPISODE TRACE: {counters}", flush=True)
        print("RESULT PASS: real model loading, Q ranking, legal actions, Laya scores and evaluator", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
TRACK5_PROBE
