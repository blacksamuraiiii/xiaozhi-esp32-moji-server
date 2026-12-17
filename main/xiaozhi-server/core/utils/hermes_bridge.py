"""呼名「hermes」：把一句话交给本机 Hermes CLI，回复走现有消息中台播报。

v0 路线：不改 Hermes gateway，不新开端口。每次呼名启动一次
`hermes chat -q <query> --oneshot -Q`（--oneshot 非交互、-Q 只输出回答），
等它返回文本后交给 notify_hub 走同一条播报路径（表情、队列、播完断链）。

配置节 `hermes_bridge`（data/.config.yaml 或 data/.config.admin.yaml）：
  enable: true            总开关（缺省 true）
  names: [hermes, 赫米斯]  呼名称呼与别名（缺省见 DEFAULT_NAMES）
  command: ""              hermes 可执行文件；空则自动找 PATH 或 ~/.local/bin/hermes
  timeout_seconds: 60     单次等待上限
  max_reply_chars: 300    播报文本上限
"""

import asyncio
import os
import shutil
import signal

from config.logger import setup_logging
from core.utils.voice_call import VOICE_HINT, clean_reply, match_call as _shared_match_call

TAG = __name__
logger = setup_logging()

DEFAULT_NAMES = [
    "hermes", "herme", "赫米斯", "赫尔墨斯", "赫密斯", "荷米斯", "赫梅斯", "小赫",
]
DEFAULT_TIMEOUT = 60
DEFAULT_MAX_CHARS = 300
EMPTY_REPLY_TEXT = "Hermes 没回话，稍后再试一次"
ONLY_NAME_REPLY = "我在"


def _config() -> dict:
    try:
        from core.utils.cache.manager import cache_manager, CacheType

        cfg = cache_manager.get(CacheType.CONFIG, "main_config") or {}
        section = cfg.get("hermes_bridge", {}) or {}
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
        "command": str(cfg.get("command") or "").strip(),
        "timeout_seconds": _int_setting(cfg.get("timeout_seconds"), DEFAULT_TIMEOUT),
        "max_reply_chars": _int_setting(cfg.get("max_reply_chars"), DEFAULT_MAX_CHARS),
        "yolo": bool(cfg.get("yolo", True)),
    }


def resolve_command(configured: str = "") -> str:
    if configured:
        return configured
    found = shutil.which("hermes")
    if found:
        return found
    fallback = os.path.expanduser("~/.local/bin/hermes")
    return fallback if os.path.isfile(fallback) else ""


def match_call(text: str, names=None):
    """本模块的呼名匹配：保留 hermes 自己的缺省称呼表（测试与老调用方兼容）。"""
    return _shared_match_call(text, _names(names))


async def ask(query: str, command: str = "", timeout: int = DEFAULT_TIMEOUT,
             max_chars: int = DEFAULT_MAX_CHARS, yolo: bool = True):
    """跑一次 hermes chat -q，返回 (ok, text)。失败 text 是给用户播报的话。

    yolo=True 时加 --yolo：语音一端没法点授权，单次调用直接放行危险命令审批
    （只作用于这一次子进程，日常 CLI 会话仍走 approvals.mode=smart）。
    --source tool 标记会话来源（Hermes 只接受内置来源值，任意字符串会让模型连接报
    invalid_params），供 ~/.hermes/scripts/hook-notify.sh 识别：回答由桥接自己播报，
    按 state.db 的 source 静默「Hermes 任务已完成」等 hook 提示音。
    （环境变量传不到 hook 子进程：hook 跑在 gateway 的进程里。）
    """
    exe = resolve_command(command)
    if not exe:
        logger.bind(tag=TAG).warning("找不到 hermes 可执行文件（hermes_bridge.command）")
        return False, EMPTY_REPLY_TEXT
    prompt = f"{query}\n\n{VOICE_HINT}"
    cmd_args = [exe, "chat", "-q", prompt, "--oneshot", "-Q"]
    if yolo:
        cmd_args.append("--yolo")
    cmd_args += ["--source", "tool"]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd_args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=os.environ.copy(),
            start_new_session=True,
        )
    except OSError as exc:
        logger.bind(tag=TAG).error(f"启动 hermes 失败: {exc}")
        return False, EMPTY_REPLY_TEXT
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        # 子进程自己会派生子进程（终端工具等），按进程组杀，别留孤儿
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.wait()
        logger.bind(tag=TAG).warning(f"hermes 超时（{timeout} 秒）: {query[:80]}")
        return False, "Hermes 这次没来得及回，稍后再试一次"
    if proc.returncode != 0:
        detail = (stderr or b"").decode("utf-8", "replace")[-300:]
        logger.bind(tag=TAG).error(f"hermes 返回码 {proc.returncode}: {detail}")
        return False, EMPTY_REPLY_TEXT
    reply = clean_reply((stdout or b"").decode("utf-8", "replace"), max_chars)
    if not reply:
        return False, EMPTY_REPLY_TEXT
    return True, reply


def _submit(conn, text: str) -> None:
    from core.handle.notifyHandle import NotifyItem, notify_hub

    device_id = getattr(conn, "device_id", None)
    if not device_id:
        logger.bind(tag=TAG).warning("呼名 hermes 但连接没有 device_id，无法播报")
        return
    notify_hub.submit(
        NotifyItem(
            device_id=device_id,
            text=text,
            emotion="happy",
            kind="speak",
            source="hermes-voice",
            close_after=True,
        )
    )


async def maybe_handle(conn, text: str) -> bool:
    """句首是呼名 hermes 时处理并返回 True；否则返回 False 交给原流程。"""
    cfg = settings()
    if not cfg["enable"]:
        return False
    found = match_call(text, cfg["names"])
    if found is None:
        return False
    content, only_name = found
    logger.bind(tag=TAG).info(
        f"呼名 hermes（device={getattr(conn, 'device_id', '?')}）: "
        f"{'仅称呼' if only_name else content[:80]}"
    )
    if only_name:
        _submit(conn, ONLY_NAME_REPLY)
        return True
    ok, reply = await ask(
        content,
        command=cfg["command"],
        timeout=cfg["timeout_seconds"],
        max_chars=cfg["max_reply_chars"],
        yolo=cfg["yolo"],
    )
    logger.bind(tag=TAG).info(f"hermes 回复（ok={ok}）: {reply[:120]}")
    _submit(conn, reply)
    return True
