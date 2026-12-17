"""Plot saved results; no modeling or inversion is run."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)

from examples.helper.plotting import plot_results

plot_results("outputs")

if Path("outputs/movie_frames").is_dir():
    import runpy

    runpy.run_path("movie.py", run_name="__main__")
