"""Plot saved results; no modeling or inversion is run."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)

from examples.helper.plotting import plot_results

plot_results("outputs")
