"""hermes_bridge：呼名匹配、回复清洗、子进程调用与 maybe_handle 分派。"""

import os
import stat

import pytest

from core.utils import hermes_bridge


def test_match_name_only():
    assert hermes_bridge.match_call("hermes") == ("", True)
    assert hermes_bridge.match_call("Hermes。") == ("", True)
    assert hermes_bridge.match_call("赫米斯") == ("", True)


def test_match_with_content_and_greetings():
    assert hermes_bridge.match_call("hermes 帮我查一下明天天气") == ("帮我查一下明天天气", False)
    assert hermes_bridge.match_call("嗨 Hermes，帮我查一下天气") == ("帮我查一下天气", False)
    assert hermes_bridge.match_call("hey hermes 把周报发我") == ("把周报发我", False)
    assert hermes_bridge.match_call("hermes帮我定个提醒") == ("帮我定个提醒", False)
    assert hermes_bridge.match_call("赫米斯 帮我看看") == ("帮我看看", False)


def test_match_with_lead_ins():
    # 真实识别原文：问一下herme现在几点？（见 2026-12-17 12:46 日志）
    assert hermes_bridge.match_call("问一下herme现在几点？") == ("现在几点", False)
    assert hermes_bridge.match_call("问一下 hermes 现在几点") == ("现在几点", False)
    assert hermes_bridge.match_call("请问hermes明天天气") == ("明天天气", False)
    assert hermes_bridge.match_call("帮我问一下 hermes 周报写完没") == ("周报写完没", False)
    assert hermes_bridge.match_call("问问她什么时候回来") is None


def test_match_rejects_non_boundary_and_normal_text():
    assert hermes_bridge.match_call("hermescode 怎么用") is None
    assert hermes_bridge.match_call("今天几号") is None
    assert hermes_bridge.match_call("帮我查一下扬州的天气") is None
    assert hermes_bridge.match_call("") is None
    assert hermes_bridge.match_call("嗨，今天天气怎么样") is None


def test_match_custom_names():
    assert hermes_bridge.match_call("小赫 帮我查天气", ["小赫"]) == ("帮我查天气", False)
    assert hermes_bridge.match_call("hermes 帮我", ["小赫"]) is None


def test_clean_reply_strips_markdown():
    raw = "## 标题\n\n**好的**，已`整理`：\n\n- 第一项\n- 第二项\n\n```python\nprint(1)\n```\n完成"
    out = hermes_bridge.clean_reply(raw)
    assert "*" not in out and "#" not in out and "`" not in out
    assert "\n" not in out
    assert out.startswith("标题")


def test_clean_reply_truncates():
    out = hermes_bridge.clean_reply("很长的回答" * 100, max_chars=20)
    assert len(out) <= 21
    assert out.endswith("。")


def _script(tmp_path, body):
    path = tmp_path / "fake-hermes"
    path.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.mark.asyncio
async def test_ask_success_runs_cli_with_voice_hint(tmp_path):
    exe = _script(tmp_path, 'printf " 收到\\n"\n')
    ok, text = await hermes_bridge.ask("帮我查天气", command=exe, timeout=10)
    assert ok is True
    assert text == "收到"


@pytest.mark.asyncio
async def test_ask_nonzero_rc(tmp_path):
    exe = _script(tmp_path, 'echo "boom" >&2\nexit 1\n')
    ok, text = await hermes_bridge.ask("帮我查天气", command=exe, timeout=10)
    assert ok is False
    assert text == hermes_bridge.EMPTY_REPLY_TEXT


@pytest.mark.asyncio
async def test_ask_timeout_kills(tmp_path):
    exe = _script(tmp_path, "sleep 5\n")
    ok, text = await hermes_bridge.ask("帮我查天气", command=exe, timeout=1)
    assert ok is False
    assert "没来得及回" in text


@pytest.mark.asyncio
async def test_ask_missing_binary():
    ok, text = await hermes_bridge.ask("帮我查天气", command="/nonexistent/hermes-bin", timeout=5)
    assert ok is False
    assert text == hermes_bridge.EMPTY_REPLY_TEXT


@pytest.mark.asyncio
async def test_ask_sets_voice_source_and_yolo_flag(tmp_path):
    exe = _script(tmp_path, 'echo "args=$*"\n')
    ok, text = await hermes_bridge.ask("帮我查天气", command=exe, timeout=10)
    assert ok is True
    assert "--yolo" in text and "--oneshot" in text and "-Q" in text
    assert "--source tool" in text


@pytest.mark.asyncio
async def test_ask_yolo_false_omits_flag(tmp_path):
    exe = _script(tmp_path, 'echo "env=$XIAOZHI_VOICE_BRIDGE args=$*"\n')
    ok, text = await hermes_bridge.ask("帮我查天气", command=exe, timeout=10, yolo=False)
    assert ok is True
    assert "env=" in text and "--yolo" not in text


@pytest.mark.asyncio
async def test_maybe_handle_only_name(monkeypatch):
    seen = []

    class Conn:
        device_id = "dev1"

    monkeypatch.setattr(hermes_bridge, "_submit", lambda conn, text: seen.append(text))
    assert await hermes_bridge.maybe_handle(Conn(), "hermes") is True
    assert seen == [hermes_bridge.ONLY_NAME_REPLY]


@pytest.mark.asyncio
async def test_maybe_handle_with_content(monkeypatch):
    calls = []
    seen = []

    class Conn:
        device_id = "dev1"

    async def fake_ask(query, command="", timeout=0, max_chars=0, yolo=False):
        calls.append(query)
        return True, "查到了，明天晴"

    monkeypatch.setattr(hermes_bridge, "ask", fake_ask)
    monkeypatch.setattr(hermes_bridge, "_submit", lambda conn, text: seen.append(text))
    assert await hermes_bridge.maybe_handle(Conn(), "hermes 明天天气") is True
    assert calls == ["明天天气"]
    assert seen == ["查到了，明天晴"]


@pytest.mark.asyncio
async def test_maybe_handle_passthrough(monkeypatch):
    class Conn:
        device_id = "dev1"

    assert await hermes_bridge.maybe_handle(Conn(), "今天几号") is False
