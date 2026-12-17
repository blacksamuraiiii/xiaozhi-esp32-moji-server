"""呼名「WorkBuddy」：把一句话作为语音任务交给 WorkBuddy 插件，回传结果经 notify_hub 播报。

与 hermes_bridge / dsh_bridge 同一套规矩：识别纠错 → 句首呼名匹配 → 交给宿主 → 回答走 notify_hub。
WorkBuddy 侧由常驻桥 voice-bridge.mjs 长轮询 GET /api/voice-task/next?source=workbuddy 取任务，
执行完 POST /api/voice-task/reply 回传最终文本；中台内存登记表见 core/utils/voice_task.py。

配置节 `wb_bridge`（data/.config.yaml 或 data/.config.admin.yaml）：
  enable: true                 总开关（缺省 true）
  names: [workbuddy, wb, …]    呼名称呼与别名（缺省见 DEFAULT_NAMES）
  timeout_seconds: 60          单次等待上限（<120s 板子空闲断链）
  max_reply_chars: 300         播报文本上限
"""

import asyncio

from config.logger import setup_logging
from core.utils.voice_call import VOICE_HINT, clean_reply, match_call
from core.utils.voice_task import registry as voice_tasks

TAG = __name__
logger = setup_logging()

SOURCE = "workbuddy"
DEFAULT_NAMES = [
    "workbuddy", "work buddy", "wb", "w b",
    "沃克巴迪", "沃克巴蒂", "沃克巴得",
]
DEFAULT_TIMEOUT = 60
DEFAULT_MAX_CHARS = 300
EMPTY_REPLY_TEXT = "WorkBuddy 没回话，稍后再试一次"
TIMEOUT_REPLY_TEXT = "WorkBuddy 这次没来得及回，稍后再试一次"
ONLY_NAME_REPLY = "我在"


def _config() -> dict:
    try:
        from core.utils.cache.manager import cache_manager, CacheType

        cfg = cache_manager.get(CacheType.CONFIG, "main_config") or {}
        section = cfg.get("wb_bridge", {}) or {}
        return section if isinstance(section, dict) else {}
    except Exception:
        return {}


def _names(values) -> list:
    if isinstance(values, str):
        values = [values]
    cleaned = [str(v).strip() for v in (values or []) if str(v).strip()]
    return cleaned or list(DEFAULT_NAMES)


def _int_setting(value, default, minimum=1):
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number >= minimum else default


def settings() -> dict:
    cfg = _config()
    return {
        "enable": bool(cfg.get("enable", True)),
        "names": _names(cfg.get("names")),
        "timeout_seconds": _int_setting(cfg.get("timeout_seconds"), DEFAULT_TIMEOUT),
        "max_reply_chars": _int_setting(cfg.get("max_reply_chars"), DEFAULT_MAX_CHARS),
    }


def match_wb(text: str, names=None):
    """WorkBuddy 呼名匹配（与 hermes / dsh 共用 voice_call 的句首规则）。"""
    return match_call(text, _names(names))


async def ask(content: str, timeout: float = DEFAULT_TIMEOUT,
              max_chars: int = DEFAULT_MAX_CHARS):
    """投递一条 WorkBuddy 语音任务并等回传。返回 (ok, text)，失败 text 给用户播报。"""
    prompt = f"{content}\n\n{VOICE_HINT}"
    task, future = voice_tasks.submit(SOURCE, prompt)
    task_id = task["id"]
    try:
        result = await asyncio.wait_for(future, timeout=timeout)
    except asyncio.TimeoutError:
        voice_tasks.discard(task_id)
        logger.bind(tag=TAG).warning(f"WorkBuddy 超时（{timeout} 秒）: {content[:80]}")
        return False, TIMEOUT_REPLY_TEXT
    if not isinstance(result, dict) or not result.get("ok"):
        error = (result or {}).get("error") if isinstance(result, dict) else ""
        logger.bind(tag=TAG).warning(f"WorkBuddy 任务失败: {str(error)[:120]}")
        return False, EMPTY_REPLY_TEXT
    reply = clean_reply(str(result.get("text") or ""), max_chars)
    if not reply:
        return False, EMPTY_REPLY_TEXT
    return True, reply


def _submit(conn, text: str) -> None:
    from core.handle.notifyHandle import NotifyItem, notify_hub

    device_id = getattr(conn, "device_id", None)
    if not device_id:
        logger.bind(tag=TAG).warning("呼名 workbuddy 但连接没有 device_id，无法播报")
        return
    notify_hub.submit(
        NotifyItem(
            device_id=device_id,
            text=text,
            emotion="happy",
            kind="speak",
            source="workbuddy-voice",
            close_after=True,
        )
    )


async def maybe_handle(conn, text: str) -> bool:
    """句首是呼名 WorkBuddy 时处理并返回 True；否则返回 False 交给原流程。"""
    cfg = settings()
    if not cfg["enable"]:
        return False
    found = match_wb(text, cfg["names"])
    if found is None:
        return False
    content, only_name = found
    logger.bind(tag=TAG).info(
        f"呼名 workbuddy（device={getattr(conn, 'device_id', '?')}）: "
        f"{'仅称呼' if only_name else content[:80]}"
    )
    if only_name:
        _submit(conn, ONLY_NAME_REPLY)
        return True
    ok, reply = await ask(
        content,
        timeout=cfg["timeout_seconds"],
        max_chars=cfg["max_reply_chars"],
    )
    logger.bind(tag=TAG).info(f"wb 回复（ok={ok}）: {reply[:120]}")
    _submit(conn, reply)
    return True
