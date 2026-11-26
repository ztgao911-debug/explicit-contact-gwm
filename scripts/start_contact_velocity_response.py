"""Start the fixed experiment clock once, before all central preparation work."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def ensure_budget(report, spec):
    report.mkdir(parents=True, exist_ok=True)
    file = report / "budget.json"
    if file.exists():
        return json.loads(file.read_text())
    if (report / "protocol.json").exists():
        raise RuntimeError("Cannot create a replacement clock for a frozen run")
    started = time.time()
    budget = {
        "wall_start_epoch": started,
        "budget_recorded_epoch": started,
        "deadline_epoch": started + 7200,
        "budget_seconds": 7200,
        "maximum_trainings": 4,
        "maximum_parallel_workers": 2,
        "threads_per_worker": 1,
        "seed": 7,
        "initial_read_allowance_seconds": 0,
        "configuration_report_directory": spec["report_directory"],
    }
    # Exclusive creation prevents concurrent drivers from replacing a clock.
    with file.open("x") as stream:
        stream.write(json.dumps(budget, indent=2) + "\n")
    return budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    spec = yaml.safe_load((ROOT / "configs/contact_velocity_response.yaml").read_text())
    report, output = ROOT / spec["report_directory"], ROOT / spec["output_directory"]
    budget = ensure_budget(report, spec)
    if time.time() >= budget["deadline_epoch"]:
        raise SystemExit("Existing budget expired; preserve it and use an independent new run")
    if (report / "protocol.json").exists() and not args.resume:
        raise SystemExit("Already frozen: --resume continues the SAME clock, never restarts it")
    output.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
    }
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/prepare_contact_velocity_response.py")],
        cwd=ROOT,
        env=env,
        check=True,
    )
    command = [sys.executable, str(ROOT / "scripts/run_contact_velocity_response.py")]
    if args.resume:
        command.append("--resume")
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
