"""voice_task：语音任务登记表（长轮询取任务 / 回传 / 超时清理）。"""

import asyncio

import pytest

from core.utils.voice_task import VoiceTaskRegistry


@pytest.mark.asyncio
async def test_submit_next_reply_roundtrip():
    reg = VoiceTaskRegistry()
    task, future = reg.submit("dsh", "x")
    got = await reg.next("dsh", 0.2)
    assert got["id"] == task["id"]
    assert got["text"] == "x"
    assert reg.reply(task["id"], "ok!", True) is True
    result = await asyncio.wait_for(future, 1)
    assert result == {"ok": True, "text": "ok!", "error": ""}


@pytest.mark.asyncio
async def test_next_waits_for_late_submit():
    reg = VoiceTaskRegistry()

    async def submit_later():
        await asyncio.sleep(0.05)
        return reg.submit("dsh", "later")

    poller = asyncio.create_task(reg.next("dsh", 1.0))
    task, future = await submit_later()
    got = await poller
    assert got["id"] == task["id"]
    assert reg.reply(task["id"], "done") is True
    await asyncio.wait_for(future, 1)


@pytest.mark.asyncio
async def test_next_timeout_returns_none():
    reg = VoiceTaskRegistry()
    assert await reg.next("dsh", 0.05) is None


@pytest.mark.asyncio
async def test_inflight_blocks_second_next():
    reg = VoiceTaskRegistry()
    task, _future = reg.submit("dsh", "a")
    first = await reg.next("dsh", 0.1)
    assert first is not None
    assert await reg.next("dsh", 0.05) is None
    assert reg.reply(task["id"], "done") is True


@pytest.mark.asyncio
async def test_reply_unknown_returns_false():
    reg = VoiceTaskRegistry()
    assert reg.reply("nope", "x") is False


@pytest.mark.asyncio
async def test_discard_pending_and_inflight():
    reg = VoiceTaskRegistry()
    t1, _f1 = reg.submit("dsh", "pending")
    assert reg.discard(t1["id"]) is True
    assert await reg.next("dsh", 0.05) is None

    t2, f2 = reg.submit("dsh", "inflight")
    got = await reg.next("dsh", 0.1)
    assert got["id"] == t2["id"]
    assert reg.discard(t2["id"]) is True
    assert f2.cancelled()
    # 在途标记一并清掉，下一条任务能取到
    t3, _f3 = reg.submit("dsh", "next")
    got3 = await reg.next("dsh", 0.1)
    assert got3["id"] == t3["id"]


@pytest.mark.asyncio
async def test_sources_isolated():
    reg = VoiceTaskRegistry()
    task, _future = reg.submit("dsh", "for-dsh")
    assert await reg.next("hermes", 0.05) is None
    got = await reg.next("dsh", 0.1)
    assert got["id"] == task["id"]
