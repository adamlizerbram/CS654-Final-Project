
from __future__ import annotations

import laya

from laya_tools.highway_to_laya import ACTIONS, available_actions
from laya_tools.zeroshot_prompts import build_prompt


class LayaAgent:
    name = "laya_zeroshot"

    def __init__(
        self,
        model_name: str = "convaiinnovations/laya",
        name: str | None = None,
        prompt: str = "baseline",
        model=None,
    ):
        if name is not None:
            self.name = name
        elif model_name != "convaiinnovations/laya":
            self.name = "laya_finetuned"
        if name is None and prompt != "baseline":
            self.name = f"{self.name}_{prompt}"
        self.model_name = model_name
        self.prompt = prompt
        if model is None:
            model = laya.load(model_name)
        self.model = model
        self.action_to_id = {
            idx_name: idx for idx, idx_name in ACTIONS.items()
        }

    def act(self, env, obs) -> int:
        state, question = build_prompt(env, self.prompt)
        result = self.model.predict(state, question)

        chosen_action = result["answers"]["action"]["choice"]
        if chosen_action not in available_actions(env):
            raise ValueError(
                f"Bad action from Laya: {chosen_action!r}"
            )

        return self.action_to_id[chosen_action]
