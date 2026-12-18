"""语音识别的文字处理：纠错替换与最近识别记录。

纠错表放在配置顶层 `asr_corrections`，格式 `{正确写法: [识别错的写法, ...]}`，
在识别文本进入意图识别/对话之前替换。匹配忽略大小写、中英文之间有无空格都算；
以英文或数字开头/结尾的写法按整词匹配（"cloud code" 不会改到 "cloud coder"）。
长的写法先替换，避免 "cloud" 抢在 "cloud code" 前面；错写不足 2 个字不生效。

SherpaASR（sense_voice）没有热词能力，纠错表是识别层的唯一补救手段。
最近 30 条识别（原文与纠错后文本）保存在内存，并写入 tmp/asr_recent.json，
用于观察真实错字后再回填 asr_corrections。
"""

import json
import os
import re
import threading
import time
from collections import deque

from config.logger import setup_logging

TAG = __name__
logger = setup_logging()

RECENT_LIMIT = 30
RECENT_FILE = "tmp/asr_recent.json"

# 默认纠错表；配置里的 asr_corrections 整个覆盖它（含 {} 表示关闭默认）。
DEFAULT_CORRECTIONS = {}

_ASCII = re.compile(r"[A-Za-z0-9]")
_TOKEN = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")
MIN_ALIAS_CHARS = 2


def _aliases(value) -> list:
    if isinstance(value, str):
        value = [value]
    return [str(a).strip() for a in (value or []) if str(a).strip()]


def _alias_regex(alias: str):
    """把一种写法变成正则：词间允许任意空格；以英文/数字开头结尾时要求整词。

    无可用 token（纯标点/表情等坏配置）返回 None，调用方跳过这条。
    """
    tokens = _TOKEN.findall(alias)
    if not tokens:
        return None
    body = r"\s*".join(re.escape(t) for t in tokens)
    if _ASCII.match(tokens[0]):
        body = r"(?<![A-Za-z0-9])" + body
    if _ASCII.match(tokens[-1]):
        body = body + r"(?![A-Za-z0-9])"
    return body


_cache = {"key": None, "rules": []}
_cache_lock = threading.Lock()


def _rules(corrections: dict) -> list:
    key = repr(sorted((str(k), tuple(_aliases(v))) for k, v in (corrections or {}).items()))
    with _cache_lock:
        if _cache["key"] == key:
            return _cache["rules"]
    pairs = []
    for target, value in (corrections or {}).items():
        target = str(target).strip()
        if not target:
            continue
        for alias in _aliases(value):
            if len(alias) < MIN_ALIAS_CHARS:
                continue
            pairs.append((alias, target))
    pairs.sort(key=lambda p: len(p[0]), reverse=True)
    rules = []
    for alias, target in pairs:
        body = _alias_regex(alias)
        if body is None:
            continue
        try:
            rules.append((re.compile(body, re.IGNORECASE), target))
        except re.error:
            # 坏配置（别名写坏）跳过，不让整张纠错表失效。
            continue
    with _cache_lock:
        _cache["key"], _cache["rules"] = key, rules
    return rules


def corrections_of(config: dict) -> dict:
    value = (config or {}).get("asr_corrections")
    if value is None:
        return dict(DEFAULT_CORRECTIONS)
    return value if isinstance(value, dict) else {}


def apply_corrections(text: str, corrections: dict) -> str:
    if not text or not corrections:
        return text
    result = text
    try:
        for pattern, target in _rules(corrections):
            # 函数替换：目标文字里的反斜杠等字符不会被当成正则反向引用（否则 re.error 冒泡）
            result = pattern.sub(lambda _match, value=target: value, result)
    except Exception:  # noqa: BLE001 - 纠错坏配置绝不挡住对话，兜底回原文
        return text
    return result


def _config() -> dict:
    try:
        from core.utils.cache.manager import cache_manager, CacheType

        cfg = cache_manager.get(CacheType.CONFIG, "main_config") or {}
        return cfg if isinstance(cfg, dict) else {}
    except Exception:
        return {}


_recent = deque(maxlen=RECENT_LIMIT)
_recent_lock = threading.Lock()


def _dump_recent_locked() -> None:
    try:
        directory = os.path.dirname(RECENT_FILE)
        if directory:
            os.makedirs(directory, exist_ok=True)
        tmp_path = RECENT_FILE + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(list(_recent), handle, ensure_ascii=False, indent=1)
        os.replace(tmp_path, RECENT_FILE)
    except OSError:
        # 落盘只是取证便利，失败不影响对话
        pass


def record(device_id: str, raw: str, text: str) -> None:
    if not raw and not text:
        return
    with _recent_lock:
        _recent.appendleft(
            {
                "time": time.time(),
                "device_id": device_id or "",
                "raw": raw or "",
                "text": text or "",
            }
        )
        _dump_recent_locked()


def recent() -> list:
    with _recent_lock:
        return list(_recent)


def correct_and_record(conn, raw_text: str) -> str:
    """对识别文本套纠错表并记入最近识别。返回纠错后的文本。"""
    cfg = _config()
    text = apply_corrections(raw_text, corrections_of(cfg))
    device_id = getattr(conn, "device_id", "") or ""
    try:
        record(device_id, raw_text, text)
    except Exception:  # noqa: BLE001 - 记录失败不能挡住对话
        pass
    if text != raw_text:
        logger.bind(tag=TAG).info(f"识别纠错: {raw_text!r} -> {text!r}")
    return text
