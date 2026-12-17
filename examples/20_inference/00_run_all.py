"""Run numerical stages in order; optional arguments select stage prefixes."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(Path(__file__).resolve().parent)

import subprocess

STAGES = [
    "01_data.py",
    "02_inference_hmc.py",
    "03_inference_laplace.py",
    "04_inference_vi.py",
    "05_inference_svgd.py",
]
nproc = int(os.environ.get("SWIT_NPROC", "1"))
selected = sys.argv[1:]
if selected and any(not any(s.startswith(k) for s in STAGES) for k in selected):
    raise SystemExit("Unknown stage; choose from: " + ", ".join(STAGES))
for stage in STAGES:
    if selected and not any(stage.startswith(k) for k in selected):
        continue
    # Data synthesis and 1-D MASW run once; inversion stages shard shots.
    distributed_stage = not stage.startswith("01_") and stage != "02_masw.py"
    command = [sys.executable]
    if nproc > 1 and distributed_stage:
        command += [
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={nproc}",
        ]
    subprocess.run(command + [stage], check=True)
