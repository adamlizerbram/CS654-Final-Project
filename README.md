# CS654 Final Project: A Laya Safety Shield for DQN

**Can a small, calibrated language model keep a reinforcement-learning driver out of crashes?**
A DQN drives in [highway-env](https://highway-env.farama.org/). Before each action, [Laya](https://github.com/NandhaKishorM/laya) reads a text description of the traffic and scores the chance the action is unsafe; risky actions are vetoed.

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#checkpoints">Checkpoints</a> ·
  <a href="#results-at-a-glance">Results</a> ·
  <a href="#project-structure">Structure</a> ·
  <a href="#where-to-go-next">Docs</a>
</p>

We compare five conditions on the same 100 evaluation scenarios of `highway-fast-v0`:

1. DQN alone
2. Laya alone, zero-shot
3. Laya alone, fine-tuned on simulator-labeled driving data
4. DQN with a zero-shot Laya shield
5. DQN with a fine-tuned Laya shield

## Results at a glance

3M-step DQN, 100 matched evaluation seeds per configuration ([details](agents/README.md#3m-step-dqn-matched-evaluation)):

| Configuration | Crash rate | Avg. speed (m/s) | Mean reward |
|---|---:|---:|---:|
| DQN alone | 14% | 28.89 | 26.46 |
| DQN + zero-shot Laya shield (0.50) | 64% | 21.74 | 16.22 |
| DQN + fine-tuned Laya shield (0.50) | **9%** | 24.80 | 23.92 |

<p align="center"><img src="figures/track5_3m_driving_outcomes.png" width="900" alt="Collision rate, average speed and mean reward for the 3M-step DQN with and without the Laya shield" /></p>

- **Fine-tuning made the shield work.** Zero-shot Laya barely tells safe from unsafe actions; fine-tuned, its safety accuracy rose from 0.50 to 0.95 and its calibration error fell from 0.30 to 0.03 ([details](laya_tools/README.md#results)).
- **The price is speed.** The fine-tuned shield cut crashes from 14 to 9 and slowed the car by about 4 m/s.
- **The threshold barely matters.** Fine-tuned scores sit near 0 or 1, so thresholds from 0.05 to 0.95 gave the same crash count.

## Quickstart

Needs [conda](https://github.com/conda-forge/miniforge) and about 5 GB of disk. A GPU speeds up Laya but is not required.

```bash
git clone https://github.com/adamlizerbram/CS654-Final-Project.git
cd CS654-Final-Project
conda env create -f environment.yml
conda activate cs654
python smoke_test.py
```

The smoke test checks the packages, highway-env, a short DQN training run, Laya and the device (CUDA, MPS or CPU). The first run downloads the base Laya weights (about 2 GB). It ends with `ALL CHECKS PASSED`, or `FAILED: <checks>` with a traceback.

Then:

```bash
python -m pytest                     # unit tests; no models or GPU needed
python -m figures.make_figures       # rebuild every figure from the committed CSVs
```

Run everything from the repo root, and run scripts as modules (`python -m laya_tools.finetune_laya`, not `python laya_tools/finetune_laya.py`).

After `environment.yml` changes, update the env:

```bash
conda env update -f environment.yml --prune
```

### Hugging Face token (optional)

`HF_TOKEN` avoids Hugging Face rate limits on downloads.

```bash
cp .env.example .env            # then fill in HF_TOKEN
set -a; source .env; set +a     # load it; once per terminal
```

## Checkpoints

The 3M-step DQN ships with the repo in [`models/dqn_3m/`](models/dqn_3m), with its training logs. All weights, including that one, are on Hugging Face at [adamlizerbram/cs654-final-project](https://huggingface.co/adamlizerbram/cs654-final-project) (Apache-2.0). Download them into `models/final/`, where the configs expect them:

```bash
hf download adamlizerbram/cs654-final-project --local-dir models/final
```

| Path | Model | Used for |
|---|---|---|
| `dqn_3m/dqn_seed0.zip` | DQN, 3M steps, seed 0; also in the repo at `models/dqn_3m/` | **Recommended.** The headline results above |
| `dqn_20k/dqn_seed{0..4}.zip` | DQN, 20k steps, seeds 0–4 | The earlier benchmark in `results/summary.csv` and the 20k-step diagnostics |
| `laya-highway/` | Laya fine-tuned for driving safety and action choice | Fine-tuned Laya agent and shield |

Laya can also load straight from the Hub: `laya.load("adamlizerbram/cs654-final-project", subfolder="laya-highway")`. The zero-shot model is the base [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya).

## Project structure

```
.
├── agents/        # everything that picks an action: DQN, Laya agent, Laya shield
├── laya_tools/    # highway state → text, dataset generation, fine-tuning, zero-shot prompts
├── eval/          # evaluation harness, benchmark runner, metrics
├── sim/           # make_env(): the one highway-env setup every method uses
├── configs/       # env settings, seed ranges, benchmark matrix
├── figures/       # plotting scripts and the report figures
├── results/       # episode and summary CSVs behind every figure
├── models/dqn_3m/ # 3M-step DQN: weights and training logs
├── examples/      # mock shield demo (no models needed)
├── tests/         # unit tests (pytest)
├── docs/plan.md   # the project plan and work split we followed
├── smoke_test.py  # checks the install end to end
└── environment.yml
```

`models/` is git-ignored except the 3M-step run in `models/dqn_3m/`; the other weights live on Hugging Face. `data/`, `videos/` and `logs/` are git-ignored.

## Where to go next

| To… | Read |
|---|---|
| Train DQN, use the Laya agent or the shield, see the shield evaluations | [agents/README.md](agents/README.md) |
| Generate Laya data, fine-tune, check calibration | [laya_tools/README.md](laya_tools/README.md) |
| Evaluate an agent or run the full benchmark | [eval/README.md](eval/README.md) |
| See which script and CSV make each figure | [figures/README.md](figures/README.md) |
| See how the work was planned and split | [docs/plan.md](docs/plan.md) |

## Troubleshooting

- **`ModuleNotFoundError: laya_tools` or `sim`:** run from the repo root, as a module (`python -m ...`).
- **`ModuleNotFoundError` for `highway_env`, `laya`, etc.:** the env isn't active; run `conda activate cs654`.
- **`You are sending unauthenticated requests to the HF Hub`, or a Laya download fails:** set `HF_TOKEN` (see [Hugging Face token](#hugging-face-token-optional)).
- **`laya: this checkpoint ships invalid temperatures ... choice:11+`:** harmless. It only affects choice questions with 11 or more options; ours have at most 5.

### Shared clusters and JupyterHub

- **`CondaError: Run 'conda init' before 'conda activate'`** in a new session:
  ```bash
  conda init bash
  source ~/.bashrc
  conda activate cs654
  ```
- **Home directory too small for the env:** create it elsewhere with `-p`, and activate it by path:
  ```bash
  conda env create -f environment.yml -p /path/with/space/cs654
  conda activate /path/with/space/cs654
  ```
- **Git asks for a password over HTTPS:** put a GitHub token in `.env` as `GH_TOKEN`, load it, and set a credential helper once:
  ```bash
  git config --global credential.https://github.com.helper '!f() { echo username=x-access-token; echo "password=$GH_TOKEN"; }; f'
  ```

## Team

| Track | Member |
|---|---|
| Evaluation harness, benchmark and metrics | Manish Thapa |
| DQN baseline | Noah Bakayou |
| Zero-shot Laya agent and prompts | Christian Huerta |
| Laya fine-tuning and calibration | Adam Lizerbram |
| Safety shield and event metrics | Bishal Rauniyar |

## License

[Apache-2.0](LICENSE).
