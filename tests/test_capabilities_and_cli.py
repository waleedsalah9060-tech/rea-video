from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from rea_video import cli

ROOT = Path(__file__).resolve().parents[1]


def test_validate_capabilities_and_matrix_up_to_date():
    matrix_path = ROOT / "rea_video" / "capabilities" / "MATRIX.md"
    before = matrix_path.read_text(encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_capabilities.py"), "--matrix"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    after = matrix_path.read_text(encoding="utf-8")
    assert after == before, "MATRIX.md is out of sync with capabilities/*.yaml"


def test_install_skill_script_bash_syntax():
    proc = subprocess.run(["bash", "-n", str(ROOT / "scripts" / "install_skill.sh")], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_cli_models_and_prefs_commands(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("REA_VIDEO_HOME", str(tmp_path / "home"))
    assert cli.main(["models"]) == 0
    out = capsys.readouterr().out
    assert "seedance" in out.lower() or "kling" in out.lower()

    assert cli.main(["prefs", "lang=en"]) == 0
    capsys.readouterr()
    assert cli.main(["prefs", "lang"]) == 0
    assert capsys.readouterr().out.strip() == "en"
