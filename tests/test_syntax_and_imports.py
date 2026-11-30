from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_all_python_files_parse_cleanly():
    py_files = sorted(list((ROOT / "rea_video").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")))
    assert py_files
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(path))


def test_no_raw_cv2_imread_or_imwrite():
    pattern = re.compile(r"\bcv2\.im(?:read|write)\s*\(")
    offenders: list[str] = []
    for path in sorted(list((ROOT / "rea_video").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py"))):
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.lstrip()
            if stripped.startswith("#") or stripped.startswith('"""'):
                continue
            if pattern.search(line):
                offenders.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert offenders == [], f"Use util.read_image / util.write_image for non-ASCII path safety: {offenders}"


def test_core_modules_import():
    for mod in (
        "rea_video.i18n",
        "rea_video.util",
        "rea_video.vlm",
        "rea_video.stems",
        "rea_video.report",
        "rea_video.pipeline",
        "rea_video.remake",
        "rea_video.code_remake",
        "rea_video.layers",
        "rea_video.redraw",
        "rea_video.videomd",
        "rea_video.cli",
    ):
        importlib.import_module(mod)
