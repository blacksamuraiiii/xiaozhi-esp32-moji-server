"""HTTP 面：/api/voice-task/next 与 /api/voice-task/reply（鉴权、契约、长轮询）。"""

import asyncio
from unittest.mock import MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import core.api.notify_handler as notify_handler_module
from core.api.notify_handler import NotifyHandler
from core.utils.voice_task import VoiceTaskRegistry

KEY = "test-voice-key"
HEADERS = {"X-Notify-Key": KEY}


def _app(handler: NotifyHandler) -> web.Application:
    app = web.Application()
    app.add_routes(
        [
            web.get("/api/voice-task/next", handler.handle_voice_task_next),
            web.post("/api/voice-task/reply", handler.handle_voice_task_reply),
        ]
    )
    return app


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch):
    monkeypatch.setattr(notify_handler_module, "voice_task_registry", VoiceTaskRegistry())
    # BaseHandler.__init__ 会调 setup_logging()（内部 asyncio.run(load_config())，在已运行的事件循环里会炸）
    monkeypatch.setattr("core.api.base_handler.setup_logging", lambda: MagicMock())


@pytest.mark.asyncio
async def test_auth_and_validation():
    handler = NotifyHandler({"server": {"auth_key": KEY}})
    async with TestClient(TestServer(_app(handler))) as client:
        r = await client.get("/api/voice-task/next?source=dsh&wait=1")
        assert r.status == 401

        r = await client.get("/api/voice-task/next?wait=1", headers=HEADERS)
        assert r.status == 400

        r = await client.get("/api/voice-task/next?source=BAD!&wait=1", headers=HEADERS)
        assert r.status == 400

        r = await client.post("/api/voice-task/reply", json={"id": "nope", "text": "x"}, headers=HEADERS)
        assert r.status == 404

        r = await client.post(
            "/api/voice-task/reply", json={"id": "x", "ok": True, "text": "  "}, headers=HEADERS
        )
        assert r.status == 400


@pytest.mark.asyncio
async def test_next_reply_roundtrip_over_http():
    handler = NotifyHandler({"server": {"auth_key": KEY}})
    reg = notify_handler_module.voice_task_registry
    async with TestClient(TestServer(_app(handler))) as client:
        task, future = reg.submit("dsh", "任务内容")

        r = await client.get("/api/voice-task/next?source=dsh&wait=1", headers=HEADERS)
        assert r.status == 200
        body = await r.json()
        assert body["ok"] is True
        assert body["task"]["id"] == task["id"]
        assert body["task"]["text"] == "任务内容"

        # 在途未回传：再取任务拿到 None
        r2 = await client.get("/api/voice-task/next?source=dsh&wait=1", headers=HEADERS)
        assert (await r2.json())["task"] is None

        # 回传结果
        r3 = await client.post(
            "/api/voice-task/reply",
            json={"id": task["id"], "text": "答案", "ok": True},
            headers=HEADERS,
        )
        assert r3.status == 200
        result = await asyncio.wait_for(future, 1)
        assert result == {"ok": True, "text": "答案", "error": ""}

        # 同一 id 再回传：已过期，404
        r4 = await client.post(
            "/api/voice-task/reply", json={"id": task["id"], "text": "又一遍"}, headers=HEADERS
        )
        assert r4.status == 404


@pytest.mark.asyncio
async def test_failure_reply_passthrough():
    handler = NotifyHandler({"server": {"auth_key": KEY}})
    reg = notify_handler_module.voice_task_registry
    async with TestClient(TestServer(_app(handler))) as client:
        task, future = reg.submit("dsh", "任务")
        await client.get("/api/voice-task/next?source=dsh&wait=1", headers=HEADERS)
        r = await client.post(
            "/api/voice-task/reply",
            json={"id": task["id"], "ok": False, "error": "需要你授权"},
            headers=HEADERS,
        )
        assert r.status == 200
        result = await asyncio.wait_for(future, 1)
        assert result["ok"] is False
        assert result["error"] == "需要你授权"
