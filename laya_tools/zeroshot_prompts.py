from laya_tools.highway_to_laya import (
    ACTION_TEXT,
    SENSING_RANGE,
    _gap_and_closing,
    action_choice_question,
    available_actions,
    describe_state,
)

PROMPTS = ["baseline", "rules", "per_action"]

RULES = (
    "You are driving the ego car on a highway. Pick the action that avoids a crash "
    "while making forward progress. Rules: "
    "1) A car ahead with a collision time under 3 seconds is dangerous: slow down, "
    "or move to a lane that is clear. "
    "2) Do not change into a lane with a car less than 10 m ahead or behind. "
    "3) If the lane ahead is clear or pulling away, keep going or speed up. "
    "4) Avoiding a crash matters more than speed."
)


def car_text(ego, car, where):
    if car is None:
        return f"nothing {where}"
    gap, closing = _gap_and_closing(ego, car)
    if gap > SENSING_RANGE:
        return f"nothing {where}"
    text = f"car {gap:.0f} m {where}"
    if closing > 0.5:
        text += f", collision in {gap / closing:.1f} s"
    elif closing < -0.5:
        text += ", pulling away"
    else:
        text += ", same speed"
    return text


def option_text(env, action):
    ego = env.unwrapped.vehicle
    road = env.unwrapped.road
    a, b, lane_id = ego.lane_index
    lane = lane_id + 1

    if action == "LANE_LEFT" or action == "LANE_RIGHT":
        offset = -1 if action == "LANE_LEFT" else 1
        front, rear = road.neighbour_vehicles(ego, (a, b, lane_id + offset))
        return (f"{ACTION_TEXT[action]}, into lane {lane + offset}: "
                f"{car_text(ego, front, 'ahead')}; {car_text(ego, rear, 'behind')}")

    front, rear = road.neighbour_vehicles(ego, ego.lane_index)
    text = f"{ACTION_TEXT[action]} (lane {lane}): {car_text(ego, front, 'ahead')}"
    if action == "FASTER":
        text += "; closes the gap faster"
    if action == "SLOWER":
        text += "; opens the gap"
    return text


def build_prompt(env, prompt="baseline"):
    if prompt not in PROMPTS:
        raise ValueError(f"unknown prompt {prompt}, pick one of {PROMPTS}")

    state = describe_state(env)
    if prompt == "baseline":
        return state, action_choice_question(env)

    criteria = {}
    for action in available_actions(env):
        if prompt == "rules":
            criteria[action] = ACTION_TEXT[action]
        else:
            criteria[action] = option_text(env, action)

    question = {"action": {"type": "choice", "instructions": RULES, "criteria": criteria}}
    return state, question


if __name__ == "__main__":
    import json
    from sim.make_env import make_env

    env = make_env()
    env.reset(seed=10000)
    for _ in range(3):
        env.step(1)
    for p in PROMPTS:
        state, q = build_prompt(env, p)
        print("===", p)
        print(state)
        print(json.dumps(q, indent=2))
        print()
