from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

from rea_video import vlm


def test_vlm_config_precedence_and_validation(monkeypatch):
    for k in list(vlm.os.environ):
        if k.startswith(("REA_VLM_", "VIDEO_ANALYSIS_", "GEMINI3_")):
            monkeypatch.delenv(k, raising=False)

    monkeypatch.setenv("VIDEO_ANALYSIS_BASE_URL", "https://gw.example.com/v1/")
    monkeypatch.setenv("VIDEO_ANALYSIS_API_KEY", "secret-key")
    monkeypatch.setenv("VIDEO_ANALYSIS_MODEL_NAME", "model-a")
    monkeypatch.setenv("GEMINI3_BASE_URL", "https://gw.example.com/v1")
    monkeypatch.setenv("GEMINI3_API_KEY", "secret-key")
    monkeypatch.setenv("GEMINI3_MODEL_NAME", "model-a, model-b")

    cfg = vlm.VLMConfig.from_env()
    assert cfg is not None
    assert cfg.base_url == "https://gw.example.com/v1"
    assert cfg.models == ["model-a", "model-b"]

    monkeypatch.setenv("REA_VLM_MEDIA", "bogus")
    with pytest.raises(ValueError, match="REA_VLM_MEDIA"):
        vlm.VLMConfig.from_env()


def test_vlm_post_uses_proxy_handler(monkeypatch):
    cfg = vlm.VLMConfig(base_url="https://api.example.com/v1", api_key="k", models=["m1"])
    client = vlm.VLMClient(cfg)
    seen: dict = {}

    monkeypatch.setattr(vlm, "_proxy_map", lambda: {"https": "http://proxy.local:8080"})

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": '{"ok": true}'}}]}).encode()

    class FakeOpener:
        def open(self, req, timeout=None):
            seen["url"] = req.full_url
            seen["timeout"] = timeout
            return FakeResp()

    def fake_build_opener(handler):
        seen["proxies"] = handler.proxies
        return FakeOpener()

    monkeypatch.setattr(urllib.request, "build_opener", fake_build_opener)
    out = client._post("m1", [{"type": "text", "text": "hi"}], 128)
    assert json.loads(out) == {"ok": True}
    assert seen["proxies"] == {"https": "http://proxy.local:8080"}


def test_vlm_video_part_fallback_does_not_exhaust_retries(monkeypatch, tmp_path):
    monkeypatch.setattr(vlm.time, "sleep", lambda _s: None)
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    cfg = vlm.VLMConfig(base_url="https://api.example.com/v1", api_key="secret", models=["m1"])
    client = vlm.VLMClient(cfg, cache_dir=tmp_path / "cache")

    calls: list[str] = []

    def fake_post(model: str, content: list[dict], max_tokens: int) -> str:
        part_type = content[0]["type"]
        calls.append(part_type)
        if len(calls) == 1:
            # First attempt hits a transient network error
            raise OSError("temporary socket reset")
        if part_type == "image_url":
            # Second attempt reaches gateway, which rejects video inside image_url with HTTP 400
            raise urllib.error.HTTPError(
                url="https://api.example.com/v1/chat/completions",
                code=400,
                msg="Bad Request",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b"video must use video_url"),
            )
        return '{"label_probs": {"live_action": 1.0}}'

    monkeypatch.setattr(client, "_post", fake_post)
    ans = client.ask_json("classify", [(clip, "video/mp4")])
    assert ans["_model"] == "m1"
    assert calls == ["image_url", "image_url", "video_url"]
    assert client.video_part == "video_url"
    assert client._part_settled is True

    # Ensure cache file never contains the API key
    cached_files = list((tmp_path / "cache").glob("*.json"))
    assert len(cached_files) == 1
    assert "secret" not in cached_files[0].read_text(encoding="utf-8")


def test_vlm_client_concurrent_model_reordering_is_thread_safe(monkeypatch, tmp_path):
    cfg = vlm.VLMConfig(base_url="https://api.example.com/v1", api_key="k", models=["m1", "m2", "m3"])
    client = vlm.VLMClient(cfg)
    img = tmp_path / "f.jpg"
    img.write_bytes(b"img")

    def fake_post(model: str, content: list[dict], max_tokens: int) -> str:
        prompt = content[-1]["text"]
        # Alternate which model succeeds so concurrent threads reorder self.models simultaneously
        want = ["m1", "m2", "m3"][int(prompt.split("-")[-1]) % 3]
        if model != want:
            raise urllib.error.HTTPError("https://x", 404, "Not Found", None, io.BytesIO(b""))  # type: ignore[arg-type]
        return json.dumps({"picked": model})

    monkeypatch.setattr(client, "_post", fake_post)
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda i: client.ask_json(f"req-{i}", [(img, "image/jpeg")]), range(18)))
    assert len(results) == 18
    assert sorted(client.models) == ["m1", "m2", "m3"]
