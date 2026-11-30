import argparse

import laya

from agents.laya_agent import LayaAgent
from eval.evaluate import evaluate_agent, write_results_csv
from laya_tools.zeroshot_prompts import PROMPTS
from sim.make_env import load_yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", nargs="+", default=PROMPTS, choices=PROMPTS)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--out", default="results/zeroshot_prompt_tuning.csv")
    args = parser.parse_args()

    seeds = load_yaml("seeds.yaml")
    start = seeds["laya_val_offset"]
    if start + args.episodes > seeds["eval_start"]:
        raise ValueError("too many episodes, would use eval seeds")
    val_seeds = range(start, start + args.episodes)

    model = laya.load("convaiinnovations/laya")

    all_rows = []
    print(f"{'prompt':<12}{'crash':>8}{'steps':>8}{'speed':>8}{'reward':>8}")
    for prompt in args.prompts:
        agent = LayaAgent(prompt=prompt, model=model)
        agent.name = f"laya_zeroshot_{prompt}"
        rows = evaluate_agent(agent, seeds=val_seeds, quiet=True)
        all_rows += rows

        n = len(rows)
        crash = sum(float(r["crashed"]) for r in rows) / n
        steps = sum(float(r["steps"]) for r in rows) / n
        speed = sum(float(r["avg_speed"]) for r in rows) / n
        reward = sum(float(r["reward"]) for r in rows) / n
        print(f"{prompt:<12}{crash:>8.2f}{steps:>8.1f}{speed:>8.1f}{reward:>8.2f}")

    write_results_csv(all_rows, args.out)
    print("saved to", args.out)


if __name__ == "__main__":
    main()
