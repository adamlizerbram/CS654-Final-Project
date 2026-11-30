import sys
import types
import unittest

from laya_tools.highway_to_laya import ACTIONS, action_choice_question, available_actions, describe_state
from laya_tools.zeroshot_prompts import PROMPTS, build_prompt
from sim.make_env import make_env


class TestPrompts(unittest.TestCase):
    def setUp(self):
        self.env = make_env()
        self.env.reset(seed=10000)

    def tearDown(self):
        self.env.close()

    def test_baseline_same_as_before(self):
        state, q = build_prompt(self.env, "baseline")
        self.assertEqual(state, describe_state(self.env))
        self.assertEqual(q, action_choice_question(self.env))

    def test_only_legal_actions(self):
        for _ in range(10):
            for prompt in PROMPTS:
                _, q = build_prompt(self.env, prompt)
                self.assertEqual(list(q["action"]["criteria"]), available_actions(self.env))
            _, _, done, trunc, _ = self.env.step(1)
            if done or trunc:
                break

    def test_per_action_lanes(self):
        _, q = build_prompt(self.env, "per_action")
        lane = self.env.unwrapped.vehicle.lane_index[2] + 1
        crit = q["action"]["criteria"]
        if "LANE_LEFT" in crit:
            self.assertIn(f"lane {lane - 1}", crit["LANE_LEFT"])
        if "LANE_RIGHT" in crit:
            self.assertIn(f"lane {lane + 1}", crit["LANE_RIGHT"])
        self.assertIn(f"lane {lane}", crit["IDLE"])

    def test_bad_prompt(self):
        with self.assertRaises(ValueError):
            build_prompt(self.env, "nope")


class TestAgent(unittest.TestCase):
    def test_agent_with_fake_model(self):
        sys.modules.setdefault("laya", types.ModuleType("laya"))
        from agents.laya_agent import LayaAgent

        questions_seen = []

        class FakeModel:
            def predict(self, state, questions):
                questions_seen.append(questions)
                first = list(questions["action"]["criteria"])[0]
                return {"answers": {"action": {"choice": first}}}

        agent = LayaAgent(prompt="per_action", model=FakeModel())
        self.assertEqual(agent.name, "laya_zeroshot_per_action")

        env = make_env()
        obs, _ = env.reset(seed=10000)
        action = agent.act(env, obs)
        self.assertEqual(ACTIONS[action], available_actions(env)[0])
        self.assertIn("Rules:", questions_seen[0]["action"]["instructions"])
        env.close()


if __name__ == "__main__":
    unittest.main()
