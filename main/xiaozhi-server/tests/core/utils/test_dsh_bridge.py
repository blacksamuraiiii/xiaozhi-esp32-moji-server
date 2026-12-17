"""dsh_bridge：呼名匹配、任务投递/回传与 maybe_handle 分派。"""

import asyncio

import pytest

from core.utils import dsh_bridge
from core.utils.voice_task import VoiceTaskRegistry


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch):
    monkeypatch.setattr(dsh_bridge, "voice_tasks", VoiceTaskRegistry())


def test_match_dsh_cases():
    assert dsh_bridge.match_dsh("dsh") == ("", True)
    assert dsh_bridge.match_dsh("问一下dsh现在几点？") == ("现在几点", False)
    assert dsh_bridge.match_dsh("请问 DSH 明天天气") == ("明天天气", False)
    assert dsh_bridge.match_dsh("摇一下迪艾斯现在几点") is None  # 非引语不误匹配
    assert dsh_bridge.match_dsh("问一下迪艾斯现在几点") == ("现在几点", False)
    assert dsh_bridge.match_dsh("今天几号") is None


@pytest.mark.asyncio
async def test_ask_roundtrip_with_plugin_client(monkeypatch):
    submitted = []

    class Conn:
        device_id = "dev1"

    monkeypatch.setattr(dsh_bridge, "_submit", lambda conn, text: submitted.append(text))

    call = asyncio.create_task(dsh_bridge.maybe_handle(Conn(), "问一下 dsh 现在几点？"))
    task = await dsh_bridge.voice_tasks.next("dsh", 0.5)
    assert task is not None
    assert "现在几点" in task["text"]
    assert dsh_bridge.VOICE_HINT in task["text"]
    assert dsh_bridge.voice_tasks.reply(task["id"], "现在是十二点", True) is True
    assert await call is True
    assert submitted == ["现在是十二点"]


@pytest.mark.asyncio
async def test_ask_timeout_cleans_registry():
    ok, text = await dsh_bridge.ask("慢任务", timeout=0.05)
    assert ok is False
    assert text == dsh_bridge.TIMEOUT_REPLY_TEXT
    # 超时后登记表清理干净：没有残留可取任务
    assert await dsh_bridge.voice_tasks.next("dsh", 0.05) is None


@pytest.mark.asyncio
async def test_ask_failure_reply_and_empty_reply():
    result = {}

    async def fake_next_and_reply(payload, key):
        async def run():
            task = await dsh_bridge.voice_tasks.next("dsh", 1.0)
            dsh_bridge.voice_tasks.reply(task["id"], payload, key)
        feeder = asyncio.create_task(run())
        out = await dsh_bridge.ask("任务", timeout=1)
        await feeder
        return out

    ok, text = await fake_next_and_reply("", True)  # 成功但空文本 → 兜底
    assert ok is False and text == dsh_bridge.EMPTY_REPLY_TEXT

    ok, text = await fake_next_and_reply("", False)  # 插件回 ok:false
    assert ok is False and text == dsh_bridge.EMPTY_REPLY_TEXT


@pytest.mark.asyncio
async def test_only_name_replies_without_task(monkeypatch):
    seen = []

    class Conn:
        device_id = "dev1"

    monkeypatch.setattr(dsh_bridge, "_submit", lambda conn, text: seen.append(text))
    assert await dsh_bridge.maybe_handle(Conn(), "dsh") is True
    assert seen == [dsh_bridge.ONLY_NAME_REPLY]
    assert await dsh_bridge.voice_tasks.next("dsh", 0.05) is None


@pytest.mark.asyncio
async def test_passthrough(monkeypatch):
    class Conn:
        device_id = "dev1"

    assert await dsh_bridge.maybe_handle(Conn(), "今天几号") is False


@pytest.mark.asyncio
async def test_disabled_passthrough(monkeypatch):
    class Conn:
        device_id = "dev1"

    monkeypatch.setattr(dsh_bridge, "settings", lambda: {
        "enable": False, "names": dsh_bridge.DEFAULT_NAMES,
        "timeout_seconds": 60, "max_reply_chars": 300,
    })
    assert await dsh_bridge.maybe_handle(Conn(), "dsh 现在几点") is False
