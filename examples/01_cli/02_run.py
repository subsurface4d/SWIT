"""Run the configured inversion and save all case artifacts."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)

from examples.helper.workflow import ExampleRunner
from swit.workflow.schema import load_config

ExampleRunner(load_config("config.yaml")).run("inversion")
