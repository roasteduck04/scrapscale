"""Exercise the real Anthropic SDK call path against a mock HTTP transport (no network, no key)."""

import json

import anthropic
import httpx2 as httpx
import pytest
from PIL import Image

from backend.app import estimators
from backend.app.config import Settings

MENU = [estimators.MenuItem(1, "Chicken rice", "Chicken Rice", 380, 15),
        estimators.MenuItem(2, "Laksa", "Noodles", 500, 0)]


def vision_with(handler) -> estimators.VisionLLM:
    v = estimators.VisionLLM.__new__(estimators.VisionLLM)
    v.client = anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    v.model = Settings().vision_model
    return v


def reply(text: str, stop_reason="end_turn"):
    return httpx.Response(200, json={
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": text}], "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 10},
    })


def test_request_shape_and_parsing():
    seen = {}

    def handler(request: httpx.Request):
        seen["body"] = json.loads(request.content)
        seen["beta"] = request.headers.get("anthropic-beta", "")
        return reply(json.dumps({"dish": "Laksa", "leftover_fraction": 1.4, "inedible_only": False,
                                 "notes": "mostly broth"}))

    out = vision_with(handler).read(Image.new("RGB", (2000, 1500)), MENU)
    assert out.dish == "Laksa" and out.leftover_fraction == 1.0  # clamped to [0, 1]

    body = seen["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in seen["beta"]
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    image, text = body["messages"][0]["content"]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/jpeg"
    assert "Chicken rice: 380 g" in text["text"] and "Laksa: 500 g" in text["text"]


def test_refusal_becomes_estimation_error():
    v = vision_with(lambda r: reply("", stop_reason="refusal"))
    with pytest.raises(estimators.EstimationError):
        v.read(Image.new("RGB", (10, 10)), MENU)


def test_auth_error_becomes_estimation_error():
    v = vision_with(lambda r: httpx.Response(401, json={"type": "error", "error": {"type": "authentication_error", "message": "bad key"}}))
    with pytest.raises(estimators.EstimationError, match="credentials"):
        v.read(Image.new("RGB", (10, 10)), MENU)
