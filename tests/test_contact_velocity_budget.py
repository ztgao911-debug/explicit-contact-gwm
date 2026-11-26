from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from start_contact_velocity_response import ensure_budget  # noqa: E402


def test_resume_never_replaces_the_original_wall_clock(tmp_path):
    spec = {"report_directory": str(tmp_path)}
    first = ensure_budget(tmp_path, spec)
    content = (tmp_path / "budget.json").read_bytes()
    second = ensure_budget(tmp_path, spec)
    assert first == second
    assert (tmp_path / "budget.json").read_bytes() == content
    assert first["deadline_epoch"] - first["wall_start_epoch"] == 7200
