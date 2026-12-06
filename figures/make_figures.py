"""Regenerate every report figure from the committed results/*.csv tables (no models or GPU needed).

  python -m figures.make_figures

Each figure module exposes plot(), returning the path(s) it wrote; add new ones to MODULES.
"""
from __future__ import annotations

import importlib

MODULES = [
    "figures.calibration",
    "figures.benchmark_plots",
    "figures.track5_regression",
    "figures.track5_matched_diagnostic",
    "figures.track5_3m_final",
    "figures.dqn_training",
]


def main() -> int:
    for name in MODULES:
        print(f"{name}: wrote {importlib.import_module(name).plot()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
