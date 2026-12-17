"""asr_text：识别后纠错与最近识别记录。"""

import json

import pytest

from core.utils import asr_text


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(asr_text, "RECENT_FILE", str(tmp_path / "asr_recent.json"))
    asr_text._recent.clear()
    asr_text._cache["key"] = None
    asr_text._cache["rules"] = []
    yield
    asr_text._recent.clear()


def test_corrections_of_missing_uses_default():
    assert asr_text.corrections_of({}) == asr_text.DEFAULT_CORRECTIONS


def test_corrections_of_explicit_dict():
    corr = {"Hermes": ["赫米斯"]}
    assert asr_text.corrections_of({"asr_corrections": corr}) == corr
    assert asr_text.corrections_of({"asr_corrections": {}}) == {}


def test_apply_basic_and_case_insensitive():
    corr = {"Hermes": ["赫米斯", "herms"]}
    assert asr_text.apply_corrections("赫米斯帮我查天气", corr) == "Hermes帮我查天气"
    assert asr_text.apply_corrections("HERMS 帮我查天气", corr) == "Hermes 帮我查天气"


def test_alias_spacing_insensitive_across_cjk_and_ascii():
    corr = {"Hermes": ["her mes"]}
    assert asr_text.apply_corrections("hermes 帮我", corr) == "Hermes 帮我"
    assert asr_text.apply_corrections("her   mes帮我", corr) == "Hermes帮我"


def test_ascii_boundary_requires_whole_word():
    corr = {"Hermes": ["herms"]}
    assert asr_text.apply_corrections("hermscoder", corr) == "hermscoder"
    assert asr_text.apply_corrections("herms coder", corr) == "Hermes coder"


def test_longer_alias_wins():
    corr = {"Hermes": ["he"], "Hermes Agent": ["hermes"]}
    # he 不足 2 字被忽略；hermes 替换成长写法
    assert asr_text.apply_corrections("hermes 帮我", corr) == "Hermes Agent 帮我"


def test_short_alias_ignored():
    corr = {"Hermes": ["赫"]}
    assert asr_text.apply_corrections("赫帮我", corr) == "赫帮我"


def test_record_and_recent_limit_and_dump(tmp_path):
    for i in range(35):
        asr_text.record("dev1", f"raw{i}", f"text{i}")
    recent = asr_text.recent()
    assert len(recent) == asr_text.RECENT_LIMIT
    assert recent[0]["raw"] == "raw34"
    saved = json.loads(
        open(asr_text.RECENT_FILE, encoding="utf-8").read()
    )
    assert len(saved) == asr_text.RECENT_LIMIT
    assert saved[0]["text"] == "text34"


def test_correct_and_record_applies_config(monkeypatch):
    monkeypatch.setattr(
        asr_text, "_config", lambda: {"asr_corrections": {"Hermes": ["赫米斯"]}}
    )

    class Conn:
        device_id = "dev1"

    out = asr_text.correct_and_record(Conn(), "赫米斯帮我定个提醒")
    assert out == "Hermes帮我定个提醒"
    recent = asr_text.recent()
    assert recent[0]["raw"] == "赫米斯帮我定个提醒"
    assert recent[0]["text"] == "Hermes帮我定个提醒"
    assert recent[0]["device_id"] == "dev1"


def test_correct_and_record_no_config_keeps_text(monkeypatch):
    monkeypatch.setattr(asr_text, "_config", lambda: {})

    class Conn:
        device_id = ""

    assert asr_text.correct_and_record(Conn(), "今天几号") == "今天几号"
    assert asr_text.recent()[0]["text"] == "今天几号"
