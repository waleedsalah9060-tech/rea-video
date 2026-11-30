from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from rea_video import cli, pipeline, remake, util, videomd


def _sample_breakdown(video_path: Path, has_audio: bool = False) -> dict:
    return {
        "schema": "rea-video/1",
        "tool": {"name": "rea-video", "version": "0.1.0"},
        "lang": "en",
        "source": {
            "path": str(video_path),
            "filename": video_path.name,
            "width": 640,
            "height": 360,
            "fps": 25.0,
            "duration": 2.0,
            "vcodec": "h264",
            "aspect_ratio": "16:9",
            "has_audio": has_audio,
            "rotation": 0,
        },
        "provenance": {},
        "summary": {
            "verdict_zh": "Live action (100%)",
            "confidence": 0.85,
            "production_mix": [{"label": "live_action", "ratio": 1.0}],
            "shot_count": 1,
        },
        "audio": {"has_audio": has_audio},
        "global_layers": {"frozen_ratio": 0.0, "boxes": []},
        "whole_video_vlm": None,
        "shots": [
            {
                "id": "shot_001",
                "index": 1,
                "start": 0.0,
                "end": 2.0,
                "duration": 2.0,
                "start_frame": 0,
                "end_frame": 50,
                "transition_in": "cut",
                "keyframes": [{"t": 0.0, "frame": 0, "role": "first", "by": "tool"}],
                "features": {"noise_sigma": 2.1},
                "faces": 0.0,
                "aspects": {},
                "overlay": {"lower_third_static": False},
                "text": {"tracks": [], "text_coverage": 0.0, "items": []},
                "layers": [],
                "embedded_assets": [],
                "deterministic": {"probs": {"live_action": 1.0}, "evidence": ["sensor noise"], "facts": {}},
                "base": {
                    "label": "live_action",
                    "label_zh": "live action",
                    "confidence": 0.85,
                    "probs": {"live_action": 1.0},
                    "decided_by": "deterministic",
                    "evidence": ["sensor noise"],
                },
                "replication": {"route_id": "R02", "route_name": "shoot", "executor": "human", "user_assets": []},
                "assets": {"sheet": "shots/shot_001.jpg", "first_frame": "shots/shot_001_first.jpg", "last_frame": "shots/shot_001_last.jpg"},
                "vlm": None,
            }
        ],
        "analysis": {"vlm": {"used": False, "status": "off"}, "ocr": False, "seconds": 0.5},
        "assets": {"storyboard": "storyboard.jpg"},
    }


def test_assemble_writes_remake_mp4_for_silent_source(monkeypatch, tmp_path):
    src_video = tmp_path / "silent_source.mp4"
    src_video.write_bytes(b"fake-source-mp4")

    bdir = tmp_path / "out"
    bdir.mkdir()
    bpath = bdir / "breakdown.json"
    bpath.write_text(json.dumps(_sample_breakdown(src_video, has_audio=False)), encoding="utf-8")

    def fake_ff(args: list[str], cwd: Path | None = None) -> None:
        target = Path(cwd / args[-1]) if cwd and not Path(args[-1]).is_absolute() else Path(args[-1])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"rendered-mp4-bytes")

    monkeypatch.setattr(remake, "_ff", fake_ff)

    rdir = bdir / "remake"
    rdir.mkdir()
    log = json.loads(remake.assemble(bpath, rdir / "results.json", rdir, overlays=False))

    remake_mp4 = Path(log["remake"])
    compare_mp4 = Path(log["compare"])
    assert remake_mp4 == rdir / "remake.mp4"
    assert remake_mp4.is_file(), "remake.mp4 must exist on disk even when source has_audio is False"
    assert compare_mp4.is_file()


def test_videomd_write_and_check_and_missing_dep_handling(monkeypatch, tmp_path):
    monkeypatch.setenv("REA_VIDEO_HOME", str(tmp_path / "home"))
    src_video = tmp_path / "demo.mp4"
    src_video.write_bytes(b"demo")
    out_dir = tmp_path / "pkg"
    (out_dir / "shots").mkdir(parents=True)
    dummy_img = np.zeros((36, 64, 3), dtype=np.uint8)
    for name in ("shot_001.jpg", "shot_001_first.jpg", "shot_001_last.jpg"):
        util.write_image(out_dir / "shots" / name, dummy_img)
    util.write_image(out_dir / "storyboard.jpg", dummy_img)

    b = _sample_breakdown(src_video, has_audio=False)
    pipeline.finalize(b, out_dir)
    assert (out_dir / "report.html").is_file()
    assert (out_dir / "report.md").is_file()
    assert (out_dir / "VIDEO.md").is_file()
    assert videomd.check(out_dir) == []

    # Simulate missing external `videomd` package at runtime via sys.modules["videomd"] = None
    monkeypatch.setitem(sys.modules, "videomd", None)
    with pytest.raises(RuntimeError, match="videomd"):
        videomd.check(out_dir)
    assert cli.main(["videomd", str(out_dir), "--check"]) == 2
