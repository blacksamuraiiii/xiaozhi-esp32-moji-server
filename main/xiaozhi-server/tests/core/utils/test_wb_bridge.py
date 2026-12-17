"""wb_bridge：WorkBuddy 呼名匹配、任务投递/回传与 maybe_handle 分派。"""

import asyncio

import pytest

from core.utils import wb_bridge
from core.utils.voice_task import VoiceTaskRegistry


@pytest.fixture(autouse=True)
def _isolated_registry(monkeypatch):
    monkeypatch.setattr(wb_bridge, "voice_tasks", VoiceTaskRegistry())


def test_match_wb_cases():
    assert wb_bridge.match_wb("workbuddy") == ("", True)
    assert wb_bridge.match_wb("问一下workbuddy现在几点？") == ("现在几点", False)
    assert wb_bridge.match_wb("请问 WorkBuddy 明天天气") == ("明天天气", False)
    assert wb_bridge.match_wb("问一下 work buddy 现在几点") == ("现在几点", False)
    assert wb_bridge.match_wb("帮我问一下 wb 几点了") == ("几点了", False)
    assert wb_bridge.match_wb("问一下沃克巴迪现在几点") == ("现在几点", False)
    assert wb_bridge.match_wb("workbuddyx 怎么用") is None
    assert wb_bridge.match_wb("今天几号") is None


@pytest.mark.asyncio
async def test_ask_roundtrip_with_plugin_client(monkeypatch):
    submitted = []

    class Conn:
        device_id = "dev1"

    monkeypatch.setattr(wb_bridge, "_submit", lambda conn, text: submitted.append(text))

    call = asyncio.create_task(wb_bridge.maybe_handle(Conn(), "问一下 workbuddy 现在几点？"))
    task = await wb_bridge.voice_tasks.next("workbuddy", 0.5)
    assert task is not None
    assert "现在几点" in task["text"]
    assert wb_bridge.VOICE_HINT in task["text"]
    assert wb_bridge.voice_tasks.reply(task["id"], "现在是十二点", True) is True
    assert await call is True
    assert submitted == ["现在是十二点"]


@pytest.mark.asyncio
async def test_ask_timeout_cleans_registry():
    ok, text = await wb_bridge.ask("慢任务", timeout=0.05)
    assert ok is False
    assert text == wb_bridge.TIMEOUT_REPLY_TEXT
    assert await wb_bridge.voice_tasks.next("workbuddy", 0.05) is None


@pytest.mark.asyncio
async def test_ask_failure_reply_and_empty_reply():
    async def run_with(payload, ok_flag):
        async def feeder():
            task = await wb_bridge.voice_tasks.next("workbuddy", 1.0)
            wb_bridge.voice_tasks.reply(task["id"], payload, ok_flag)
        fe = asyncio.create_task(feeder())
        out = await wb_bridge.ask("任务", timeout=1)
        await fe
        return out

    ok, text = await run_with("", True)
    assert ok is False and text == wb_bridge.EMPTY_REPLY_TEXT

    ok, text = await run_with("", False)
    assert ok is False and text == wb_bridge.EMPTY_REPLY_TEXT


@pytest.mark.asyncio
async def test_only_name_replies_without_task(monkeypatch):
    seen = []

    class Conn:
        device_id = "dev1"

    monkeypatch.setattr(wb_bridge, "_submit", lambda conn, text: seen.append(text))
    assert await wb_bridge.maybe_handle(Conn(), "workbuddy") is True
    assert seen == [wb_bridge.ONLY_NAME_REPLY]
    assert await wb_bridge.voice_tasks.next("workbuddy", 0.05) is None


@pytest.mark.asyncio
async def test_passthrough(monkeypatch):
    class Conn:
        device_id = "dev1"

    assert await wb_bridge.maybe_handle(Conn(), "今天几号") is False


@pytest.mark.asyncio
async def test_disabled_passthrough(monkeypatch):
    class Conn:
        device_id = "dev1"

    monkeypatch.setattr(wb_bridge, "settings", lambda: {
        "enable": False, "names": wb_bridge.DEFAULT_NAMES,
        "timeout_seconds": 60, "max_reply_chars": 300,
    })
    assert await wb_bridge.maybe_handle(Conn(), "workbuddy 现在几点") is False
