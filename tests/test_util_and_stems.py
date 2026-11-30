from __future__ import annotations

import sys
import types
import urllib.request

import numpy as np

from rea_video import redraw, stems, util


def test_model_threads_env_override(monkeypatch):
    monkeypatch.setenv("REA_VIDEO_THREADS", "3")
    assert util.model_threads() == 3

    monkeypatch.setenv("REA_VIDEO_THREADS", "invalid")
    n = util.model_threads()
    assert 1 <= n <= util.MAX_MODEL_THREADS


def test_stems_session_applies_intra_op_threads(monkeypatch, tmp_path):
    dummy_model = tmp_path / "dummy.onnx"
    dummy_model.write_bytes(b"onnx")
    monkeypatch.setenv("REA_VIDEO_THREADS", "5")
    monkeypatch.setattr(stems, "ensure_model", lambda force=False: dummy_model)

    captured: dict = {}

    class FakeSessionOptions:
        def __init__(self):
            self.intra_op_num_threads = 0

    def fake_inference_session(path, sess_options=None, providers=None):
        captured["path"] = path
        captured["threads"] = getattr(sess_options, "intra_op_num_threads", None)
        captured["providers"] = providers
        return "fake-session"

    fake_ort = types.SimpleNamespace(SessionOptions=FakeSessionOptions, InferenceSession=fake_inference_session)
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    sess = stems._session()
    assert sess == "fake-session"
    assert captured["path"] == str(dummy_model)
    assert captured["threads"] == 5
    assert captured["providers"] == ["CPUExecutionProvider"]


def test_proxy_map_windows_no_proxy_merges_registry(monkeypatch):
    monkeypatch.setattr(util.os, "name", "nt")
    monkeypatch.setattr(urllib.request, "getproxies_environment", lambda: {"no": "localhost,127.0.0.1"})
    monkeypatch.setattr(urllib.request, "getproxies_registry", lambda: {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"}, raising=False)

    merged = util._proxy_map()
    assert merged["http"] == "http://127.0.0.1:7890"
    assert merged["no"] == "localhost,127.0.0.1"


def test_unicode_image_io_roundtrip(tmp_path):
    uni_dir = tmp_path / "مسار_عربي_中文_테스트"
    bgr = np.zeros((24, 32, 3), dtype=np.uint8)
    bgr[:, :, 1] = 180
    jpg_path = uni_dir / "صورة_帧.png"
    assert util.write_image(jpg_path, bgr)
    loaded = util.read_image(jpg_path)
    assert loaded is not None and loaded.shape == (24, 32, 3)
    assert int(loaded[10, 10, 1]) == 180

    rgba = np.zeros((16, 20, 4), dtype=np.uint8)
    rgba[:, :, 2] = 220
    rgba[:, :, 3] = 128
    cutout_path = uni_dir / "طبقة_抠图.png"
    assert redraw._write_image(cutout_path, rgba)
    loaded_rgba = redraw._read_image(cutout_path, flags=-1)  # cv2.IMREAD_UNCHANGED == -1
    assert loaded_rgba is not None and loaded_rgba.shape == (16, 20, 4)
    assert int(loaded_rgba[5, 5, 3]) == 128
