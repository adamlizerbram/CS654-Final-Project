from __future__ import annotations

import re
import unittest
from pathlib import Path

from figures.make_figures import MODULES

FIGURES = Path(__file__).resolve().parent.parent / "figures"


class MakeFiguresTest(unittest.TestCase):
    def test_every_plot_module_is_registered(self):
        with_plot = {
            f"figures.{p.stem}"
            for p in FIGURES.glob("*.py")
            if re.search(r"^def plot\(", p.read_text(encoding="utf-8"), re.M)
        }
        self.assertEqual(with_plot, set(MODULES))


if __name__ == "__main__":
    unittest.main()
