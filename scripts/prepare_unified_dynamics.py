"""Prepare independent output roots and a budget, without resetting an old run."""

from __future__ import annotations

import json
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = yaml.safe_load((ROOT / "configs/unified_dynamics.yaml").read_text())
    report, output = ROOT / config["report_directory"], ROOT / config["output_directory"]
    report.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    file = report / "budget.json"
    if file.exists():
        print("Existing budget and all results retained")
        return
    if (report / "protocol.json").exists():
        raise RuntimeError("Refuse to replace a frozen experiment's budget")
    started = time.time()
    file.write_text(
        json.dumps(
            {
                "wall_start_epoch": started,
                "deadline_epoch": started + config["wall_clock_budget_seconds"],
                "budget_seconds": config["wall_clock_budget_seconds"],
                "maximum_trainings": 4,
                "seed": 7,
                "updates_each": 500,
            },
            indent=2,
        )
        + "\n"
    )
    print("Independent roots and original 2-hour budget ready")


if __name__ == "__main__":
    main()
