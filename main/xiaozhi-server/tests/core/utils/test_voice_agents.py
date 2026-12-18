"""voice_agents：配置驱动的呼名分发（queue 任务中转 / command 子进程）。"""

import asyncio
import stat

import pytest

from core.utils import voice_agents
from core.utils.voice_task import VoiceTaskRegistry


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(voice_agents, "voice_tasks", VoiceTaskRegistry())
    monkeypatch.setattr(voice_agents, "_config", lambda: {})


# ── 配置与匹配 ────────────────────────────────────────────────

def test_load_agents_defaults_order_and_modes():
    agents = voice_agents.load_agents({})
    ids = [a["id"] for a in agents]
    assert ids == ["hermes", "dsh", "workbuddy"]
    by_id = {a["id"]: a for a in agents}
    assert by_id["hermes"]["mode"] == "command"
    assert by_id["dsh"]["mode"] == "queue" and by_id["dsh"]["source"] == "dsh"
    assert by_id["workbuddy"]["mode"] == "queue" and by_id["workbuddy"]["source"] == "workbuddy"


def test_load_agents_override_and_custom_queue_agent():
    agents = voice_agents.load_agents({
        "dsh": {"enable": False},
        "myagent": {"names": ["小艾"], "mode": "queue", "label": "小艾"},
    })
    ids = [a["id"] for a in agents]
    assert "dsh" not in ids
    assert "myagent" in ids
    mine = next(a for a in agents if a["id"] == "myagent")
    assert mine["source"] == "myagent" and mine["label"] == "小艾"


def test_load_agents_skips_invalid_entries():
    agents = voice_agents.load_agents({
        "badmode": {"names": ["x"], "mode": "weird"},
        "nonames": {"names": [], "mode": "queue"},
        "badsource": {"names": ["x"], "mode": "queue", "source": "Bad Source!"},
        "false_agent": False,
    })
    ids = [a["id"] for a in agents]
    assert not {"badmode", "nonames", "badsource", "false_agent"} & set(ids)


def test_find_agent_matching_all_defaults():
    assert voice_agents.find_agent("hermes")[1] == ("", True)
    assert voice_agents.find_agent("问一下herme现在几点？")[1] == ("现在几点", False)
    assert voice_agents.find_agent("嗨 Hermes，帮我查一下天气")[1] == ("帮我查一下天气", False)
    assert voice_agents.find_agent("问一下dsh现在几点？")[0]["id"] == "dsh"
    assert voice_agents.find_agent("问一下迪艾斯现在几点")[1] == ("现在几点", False)
    assert voice_agents.find_agent("问一下 work buddy 现在几点")[0]["id"] == "workbuddy"
    # 真实 ASR 原文（2026-12-17 15:56 日志）：帮我问一下work body现在几点。
    assert voice_agents.find_agent("帮我问一下work body现在几点。") == (
        voice_agents.find_agent("workbuddy")[0], ("现在几点", False)
    )
    assert voice_agents.find_agent("问一下 work budy 现在几点")[0]["id"] == "workbuddy"
    assert voice_agents.find_agent("帮我问一下 wb 几点了")[1] == ("几点了", False)
    assert voice_agents.find_agent("问一下沃克巴迪现在几点")[1] == ("现在几点", False)
    assert voice_agents.find_agent("hermescode 怎么用") is None
    assert voice_agents.find_agent("今天几号") is None
    assert voice_agents.find_agent("问问她什么时候回来") is None


def test_find_agent_disabled_via_config():
    overrides = {"dsh": {"enable": False}}
    assert voice_agents.find_agent("问一下 dsh 现在几点", overrides) is None


# ── queue 模式 ─────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_queue_dsh_roundtrip(monkeypatch):
    submitted = []

    class Conn:
        device_id = "dev1"

    monkeypatch.setattr(voice_agents, "_submit", lambda agent, conn, text: submitted.append(
        (agent["id"], text)))

    call = asyncio.create_task(voice_agents.maybe_handle(Conn(), "问一下 dsh 现在几点？"))
    task = await voice_agents.voice_tasks.next("dsh", 0.5)
    assert task is not None and "现在几点" in task["text"]
    assert voice_agents.VOICE_HINT in task["text"]
    assert voice_agents.voice_tasks.reply(task["id"], "现在是十二点", True) is True
    assert await call is True
    assert submitted == [("dsh", "现在是十二点")]


@pytest.mark.asyncio
async def test_queue_custom_agent_zero_code(monkeypatch):
    submitted = []

    class Conn:
        device_id = "dev1"

    monkeypatch.setattr(voice_agents, "_config", lambda: {
        "extra": {"names": ["小艾"], "mode": "queue", "label": "小艾"},
    })
    monkeypatch.setattr(voice_agents, "_submit", lambda agent, conn, text: submitted.append(
        (agent["id"], text)))

    call = asyncio.create_task(voice_agents.maybe_handle(Conn(), "问一下 小艾 几点了"))
    task = await voice_agents.voice_tasks.next("extra", 0.5)
    assert task is not None
    assert voice_agents.voice_tasks.reply(task["id"], "三点了", True) is True
    assert await call is True
    assert submitted == [("extra", "三点了")]


@pytest.mark.asyncio
async def test_queue_timeout_and_failures():
    agent = voice_agents.load_agents({})[1]  # dsh
    ok, text = await voice_agents._ask_queue({**agent, "timeout_seconds": 0.05}, "慢任务")
    assert ok is False and text == "DSH 这次没来得及回，稍后再试一次"
    assert await voice_agents.voice_tasks.next("dsh", 0.05) is None

    async def feed(payload, ok_flag):
        async def responder():
            task = await voice_agents.voice_tasks.next("dsh", 1.0)
            voice_agents.voice_tasks.reply(task["id"], payload, ok_flag)
        r = asyncio.create_task(responder())
        out = await voice_agents._ask_queue(agent, "任务")
        await r
        return out

    ok, text = await feed("", True)
    assert ok is False and text == "DSH 没回话，稍后再试一次"
    ok, text = await feed("", False)
    assert ok is False and text == "DSH 没回话，稍后再试一次"


@pytest.mark.asyncio
async def test_queue_no_active_session_hint_is_spoken():
    agent = voice_agents.load_agents({})[2]  # workbuddy

    async def responder():
        task = await voice_agents.voice_tasks.next("workbuddy", 1.0)
        voice_agents.voice_tasks.reply(
            task["id"], "", False, "WorkBuddy 没有活跃会话，请先在 WorkBuddy 里说句话"
        )

    r = asyncio.create_task(responder())
    ok, text = await voice_agents._ask_queue(agent, "现在几点")
    await r
    assert ok is False
    assert text == "WorkBuddy 没有活跃会话，请先在 WorkBuddy 里说句话"


@pytest.mark.asyncio
async def test_only_name_reply(monkeypatch):
    seen = []

    class Conn:
        device_id = "dev1"

    monkeypatch.setattr(voice_agents, "_submit", lambda agent, conn, text: seen.append(text))
    assert await voice_agents.maybe_handle(Conn(), "hermes") is True
    assert seen == ["我在"]
    assert await voice_agents.voice_tasks.next("hermes", 0.05) is None


@pytest.mark.asyncio
async def test_passthrough(monkeypatch):
    class Conn:
        device_id = "dev1"

    assert await voice_agents.maybe_handle(Conn(), "今天几号") is False
    monkeypatch.setattr(voice_agents, "_config", lambda: {"dsh": {"enable": False}})
    assert await voice_agents.maybe_handle(Conn(), "问一下 dsh 现在几点") is False


# ── command 模式（hermes 同款） ────────────────────────────────

def _script(tmp_path, body):
    path = tmp_path / "fake-agent"
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


def _cmd_agent(command, timeout=10, yolo=True, args=None):
    return {
        "id": "fake", "label": "Fake", "log_tag": "fake", "mode": "command",
        "names": ["fake"], "timeout_seconds": timeout, "max_reply_chars": 300,
        "command": command,
        "args": args or ["chat", "-q", "{prompt}", "--oneshot", "-Q", "--source", "tool"],
        "yolo": yolo, "yolo_flag": "--yolo",
    }


@pytest.mark.asyncio
async def test_command_success_with_yolo_and_prompt(tmp_path):
    exe = _script(tmp_path, 'echo "args=$*"\nprintf " 收到\\n"\n')
    ok, text = await voice_agents._ask_command(_cmd_agent(exe), "帮我查天气")
    assert ok is True
    assert "--yolo" in text and "--source tool" in text and "--oneshot" in text
    assert "帮我查天气" in text


@pytest.mark.asyncio
async def test_command_yolo_off_omits_flag(tmp_path):
    exe = _script(tmp_path, 'echo "args=$*"\n')
    ok, text = await voice_agents._ask_command(_cmd_agent(exe, yolo=False), "查天气")
    assert ok is True and "--yolo" not in text


@pytest.mark.asyncio
async def test_command_failure_modes(tmp_path):
    rc1 = _script(tmp_path, 'echo "boom" >&2\nexit 1\n')
    ok, text = await voice_agents._ask_command(_cmd_agent(rc1), "x")
    assert ok is False and text == "Fake 没回话，稍后再试一次"

    ok, text = await voice_agents._ask_command(_cmd_agent("/nonexistent/x"), "x")
    assert ok is False and text == "Fake 没回话，稍后再试一次"

    slow = _script(tmp_path, "sleep 5\n")
    ok, text = await voice_agents._ask_command(_cmd_agent(slow, timeout=0.2), "x")
    assert ok is False and text == "Fake 这次没来得及回，稍后再试一次"
