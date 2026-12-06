"""Plot the measured 3M DQN evaluation; run python -m figures.track5_3m_final."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
PREFIX = ROOT / 'results/track5_3m_0439697_final_v1_'
CONDITIONS = [('dqn_3m', ''), ('shield_zeroshot', '0.5'),
              ('shield_finetuned', '0.05'), ('shield_finetuned', '0.5'),
              ('shield_finetuned', '0.95')]
LABELS = ['DQN\nbaseline', 'DQN + zero-shot\nLaya (0.50)',
          'DQN + fine-tuned\nLaya (0.05)', 'DQN + fine-tuned\nLaya (0.50)',
          'DQN + fine-tuned\nLaya (0.95)']
COLORS = ['#4b6b87', '#c05a43', '#d98949', '#418f72', '#8a6eb3']


def read(name):
    with Path(str(PREFIX) + name + '.csv').open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def load_data():
    episodes, events, summaries = (read(name) for name in ('episodes', 'shield_events', 'summary'))
    key = lambda r: (r['method'], r['threshold'], int(r['env_seed']))
    expected = {(method, threshold, seed) for method, threshold in CONDITIONS
                for seed in range(100000, 100100)}
    if len(episodes) != 500 or len({key(r) for r in episodes}) != 500 or {key(r) for r in episodes} != expected:
        raise ValueError('Invalid matched episode records')
    if len(events) != 400 or len({key(r) for r in events}) != 400 or {key(r) for r in events} != {k for k in expected if k[0] != 'dqn_3m'}:
        raise ValueError('Invalid shield-event records')
    if len(summaries) != 5:
        raise ValueError('Expected five summary rows')
    groups = [[r for r in episodes if (r['method'], r['threshold']) == c] for c in CONDITIONS]
    event_groups = [[r for r in events if (r['method'], r['threshold']) == c] for c in CONDITIONS[1:]]
    for condition, group in zip(CONDITIONS, groups):
        matching = [r for r in summaries if (r['method'], r['threshold']) == condition]
        if len(matching) != 1 or int(matching[0]['n_episodes']) != 100:
            raise ValueError('Invalid summary condition')
        summary = matching[0]
        for field, values in [('crash_rate_mean', [int(r['crashed']) for r in group]),
                              ('avg_speed_mean', [float(r['avg_speed']) for r in group]),
                              ('reward_mean', [float(r['reward']) for r in group])]:
            if abs(float(summary[field]) - mean(values)) > 0.000051:
                raise ValueError('Summary disagrees with episode data')
        if condition[1] and abs(float(summary['override_rate_mean']) - mean(int(r['overrides']) / int(r['steps']) for r in group)) > 0.000051:
            raise ValueError('Override summary disagrees with episodes')
    for group, event_group in zip(groups[1:], event_groups):
        episode_steps = {r['env_seed']: int(r['steps']) for r in group}
        if any(int(r['shield_decisions']) != episode_steps[r['env_seed']] for r in event_group):
            raise ValueError('Shield decision count disagrees with episodes')
    return groups, event_groups


def bars(ax, values, labels, colors, ylabel):
    for i, (value, color) in enumerate(zip(values, colors)):
        ax.bar(i, value, color=color, width=0.7)
        ax.annotate(f'{value:.1f}', (i, value), xytext=(0, 4),
                    textcoords='offset points', ha='center', fontsize=8)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y', alpha=0.25)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(1, ax.get_ylim()[1] * 1.2))


def plot() -> list[Path]:
    groups, events = load_data()
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    try:
        bars(axes[0], [100 * mean(int(r['crashed']) for r in g) for g in groups], LABELS, COLORS, 'Collision rate (%)')
        bars(axes[1], [mean(float(r['avg_speed']) for r in g) for g in groups], LABELS, COLORS, 'Average speed (m/s)')
        bars(axes[2], [mean(float(r['reward']) for r in g) for g in groups], LABELS, COLORS, 'Mean episode reward')
        fig.suptitle('3M-step DQN and Laya Shield: Driving Outcomes', fontsize=14)
        fig.text(0.5, 0.02, 'DQN training seed 0 · 100 matched evaluation seeds per configuration (100000–100099)', ha='center', fontsize=10)
        fig.tight_layout(rect=(0, 0.075, 1, 0.93))
        fig.savefig(ROOT / 'figures/track5_3m_driving_outcomes.png', dpi=200)
    finally:
        plt.close(fig)

    baseline = {int(r['env_seed']): int(r['crashed']) for r in groups[0]}
    shield = {int(r['env_seed']): int(r['crashed']) for r in groups[3]}
    if set(baseline) != set(shield) or len(baseline) != 100:
        raise ValueError('Expected 100 matched baseline and shield scenarios')
    pairs = [(baseline[seed], shield[seed]) for seed in sorted(baseline)]
    values = [pairs.count(pair) for pair in ((0, 0), (1, 0), (0, 1), (1, 1))]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    try:
        bars(ax, values, ['Neither\ncrashed', 'DQN crashed\nonly',
                          'Shielded DQN\ncrashed only', 'Both\ncrashed'],
             ['#418f72', '#4b6b87', '#d98949', '#8a6eb3'],
             'Number of evaluation scenarios')
        ax.set_title('Collision Outcomes: 3M DQN vs. Fine-Tuned Laya Shield (0.50)', fontsize=12)
        fig.text(0.5, 0.02,
                 '100 matched HighwayEnv scenarios evaluated once with DQN alone and once with\n'
                 'DQN + fine-tuned Laya shielding at threshold 0.50.', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, 0.10, 1, 0.97))
        fig.savefig(ROOT / 'figures/track5_3m_paired_collisions.png', dpi=200)
    finally:
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    try:
        rates = [100 * mean(int(r['overrides']) / int(r['steps']) for r in g) for g in groups[1:]]
        fallbacks = [sum(int(r['fallbacks']) for r in group) for group in events]
        bars(axes[0], rates, LABELS[1:], COLORS[1:], 'Mean episode override rate (%)')
        bars(axes[1], fallbacks, LABELS[1:], COLORS[1:], 'All-unsafe fallback events (total)')
        fig.suptitle('3M-step DQN and Laya Shield: Interventions', fontsize=14)
        fig.text(0.5, 0.02, 'DQN training seed 0 · 100 matched episodes per shield configuration', ha='center', fontsize=10)
        fig.tight_layout(rect=(0, 0.075, 1, 0.93))
        fig.savefig(ROOT / 'figures/track5_3m_interventions.png', dpi=200)
    finally:
        plt.close(fig)
    return [ROOT / f'figures/track5_3m_{n}.png' for n in ('driving_outcomes', 'paired_collisions', 'interventions')]


if __name__ == '__main__':
    plot()
