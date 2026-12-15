"""Yerel medyayı ve gerçek SDK'nın HTTP yükünü ağ/anahtar olmadan doğrular."""
import asyncio
import base64
import json

try:
    import httpx2 as httpx  # OpenAI SDK 3+
except ImportError:
    import httpx  # OpenAI SDK 1/2
import pytest
from openai import AsyncOpenAI, BadRequestError
from PIL import Image

from src.captioning.infer import main
from src.evren.client import EvrenClient
from src.evren.media import image_part, sample_video, video_info, video_part
from src.evidence.schema import validate_evidence


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "ornek.png"
    Image.new("RGB", (64, 32), "green").save(path)
    return path


@pytest.fixture
def video(tmp_path):
    import cv2
    import numpy as np
    path = tmp_path / "ornek.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 32))
    assert writer.isOpened()
    for level in range(5):
        writer.write(np.full((32, 64, 3), level * 40, dtype=np.uint8))
    writer.release()
    return path


def test_image_bytes_and_mime_are_from_content(image, tmp_path):
    renamed = tmp_path / "yanlis-uzanti.jpg"
    renamed.write_bytes(image.read_bytes())
    url = image_part(renamed)["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == image.read_bytes()
    with pytest.raises(ValueError, match="boyutu"):
        image_part(image, max_bytes=1)
    bad = tmp_path / "bozuk.png"
    bad.write_text("görüntü değil")
    with pytest.raises(OSError):
        image_part(bad)


def test_video_sampling_keeps_frame_indices_and_times(video):
    parts, info = sample_video(video, max_frames=3, max_edge=32, jpeg_quality=80)
    assert info["n_frames"] == 5 and info["duration_s"] == pytest.approx(0.5)
    assert info["sampled_frames"] == [{"frame": 0, "time_s": 0},
                                       {"frame": 2, "time_s": 0.2},
                                       {"frame": 4, "time_s": 0.4}]
    assert len(parts) == 6
    import io
    for part in parts[1::2]:
        frame = Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",", 1)[1])))
        assert frame.size == (32, 16)


def test_native_video_limits_and_original_bytes(video):
    with pytest.raises(ValueError, match="belirlenen sınır"):
        video_part(video, max_duration_s=0.1)
    with pytest.raises(ValueError, match="boyutu"):
        video_part(video, max_bytes=1)
    with pytest.raises(ValueError, match="piksel"):
        video_part(video, max_pixels=1)
    url = video_part(video, max_duration_s=1)["video_url"]["url"]
    assert base64.b64decode(url.split(",", 1)[1]) == video.read_bytes()
    assert video_info(video)["fps"] == pytest.approx(10)


def test_small_video_does_not_repeat_frames(video):
    _, info = sample_video(video, max_frames=100, max_edge=1024, jpeg_quality=85)
    assert [x["frame"] for x in info["sampled_frames"]] == list(range(5))
    with pytest.raises(ValueError):
        sample_video(video, max_frames=0, max_edge=32, jpeg_quality=80)


def test_sdk_multimodal_payload_and_model_metadata(image, video):
    requests = []

    async def handler(request):
        requests.append(request)
        if request.method == "GET":
            return httpx.Response(200, json={"id": "qwen3-vl-30b", "object": "model",
                                             "created": 1, "owned_by": "evren",
                                             "limits": {"max_video_duration_s": 5}})
        return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 1,
                                        "model": "qwen3-vl-30b", "choices": [{"index": 0,
                                        "message": {"role": "assistant", "content": " Bir sahne. "},
                                        "finish_reason": "stop"}],
                                        "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}})

    async def run():
        sdk = AsyncOpenAI(api_key="test-key", base_url="https://evren.invalid/v1",
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), max_retries=0)
        client = EvrenClient("unused", "unused", _client=sdk)
        try:
            assert (await client.model_info("qwen3-vl-30b"))["limits"]["max_video_duration_s"] == 5
            assert await client.chat_image("qwen3-vl-30b", image, "Anlat") == "Bir sahne."
            assert await client.chat_video("qwen3-vl-30b", video, "Anlat") == "Bir sahne."
            result, metadata = await client.chat_video_frames("qwen3-vl-30b", video, "Anlat",
                                                              max_frames=2, max_edge=64, jpeg_quality=85)
            assert result == "Bir sahne." and len(metadata["sampled_frames"]) == 2
            assert client.usage == {"requests": 3, "prompt_tokens": 30, "completion_tokens": 9}
        finally:
            await client.aclose()

    asyncio.run(run())
    assert requests[0].url.path == "/v1/models/qwen3-vl-30b"
    payloads = [json.loads(r.content) for r in requests[1:]]
    assert payloads[0]["messages"][0]["content"][1]["type"] == "image_url"
    assert payloads[1]["messages"][0]["content"][1]["type"] == "video_url"
    assert payloads[2]["messages"][0]["content"][1]["text"].startswith("Kare 0;")


def test_rejected_native_video_does_not_silently_switch_method(video):
    requests = []

    async def handler(request):
        requests.append(request)
        return httpx.Response(400, json={"error": {"message": "video disabled", "type": "invalid_request_error"}})

    async def run():
        sdk = AsyncOpenAI(api_key="test-key", base_url="https://evren.invalid/v1",
                          http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), max_retries=0)
        client = EvrenClient("unused", "unused", _client=sdk)
        try:
            with pytest.raises(BadRequestError):
                await client.chat_video("qwen3-vl-30b", video, "Anlat")
        finally:
            await client.aclose()

    asyncio.run(run())
    assert len(requests) == 1


def test_dry_run_needs_no_secrets_or_api(image, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("dry-run API istemcisi oluşturmamalı")
    monkeypatch.setattr(EvrenClient, "from_config", forbidden)
    assert main(["--image", str(image), "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert json.loads(output)["api_called"] is False
    assert "base64" not in output


@pytest.mark.parametrize("mode", ["frames", "native"])
def test_cli_writes_schema_valid_evidence_and_sampling(video, tmp_path, monkeypatch, mode):
    class Fake:
        usage = {"requests": 1, "prompt_tokens": 20, "completion_tokens": 4}
        closed = False

        async def chat(self, model, messages, **kw):
            return "Açık alanda bir nesne görülüyor.", "stop"

        async def aclose(self):
            self.closed = True

    fake = Fake()
    monkeypatch.setattr(EvrenClient, "from_config", lambda *args: fake)
    destination = tmp_path / "evidence.json"
    assert main(["--video", str(video), "--video-mode", mode, "--out", str(destination)]) == 0
    assert not validate_evidence(json.loads(destination.read_text()))
    run = json.loads(destination.with_suffix(".run.json").read_text())
    assert run["sampling"]["mode"] == mode
    if mode == "frames":
        assert len(run["sampling"]["sampled_frames"]) == 5
    else:
        assert run["sampling"]["gateway_support_verified"] is True
    assert fake.closed
    assert main(["--video", str(video), "--out", str(destination)]) == 1
