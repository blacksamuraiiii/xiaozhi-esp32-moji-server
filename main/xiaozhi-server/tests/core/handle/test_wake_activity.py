"""唤醒/开始拾音刷新活动时间：长连接静默 >120 秒后首次唤醒不应被 no_voice 立刻断链。"""

import json
import types

import pytest

from core.handle.helloHandle import handleHelloMessage
from core.handle.textHandler.listenMessageHandler import ListenTextMessageHandler


class _WS:
    async def send(self, data):
        self.sent = data


@pytest.mark.asyncio
async def test_listen_start_refreshes_last_activity_time():
    conn = types.SimpleNamespace(
        last_activity_time=1.0,
        discard_queued_audio=lambda: None,
        reset_audio_states=lambda: None,
    )
    await ListenTextMessageHandler().handle(conn, {"state": "start"})
    assert conn.last_activity_time > 1_000_000


@pytest.mark.asyncio
async def test_hello_refreshes_last_activity_time():
    conn = types.SimpleNamespace(
        last_activity_time=1.0,
        welcome_msg={"type": "hello"},
        websocket=_WS(),
    )
    await handleHelloMessage(conn, {"features": None, "audio_params": None})
    assert json.loads(conn.websocket.sent)["type"] == "hello"
    assert conn.last_activity_time > 1_000_000
