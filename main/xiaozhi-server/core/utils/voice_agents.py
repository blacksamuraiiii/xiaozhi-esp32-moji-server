"""呼名转 agent 的统一分发（配置驱动）：新增 agent 只改配置，不再写一个 xx_bridge。

配置节 `voice_agents`（data/.config.yaml 或 data/.config.admin.yaml，按 id 覆盖缺省）：
  <id>:
    enable: true                 总开关（缺省 true）
    label: "DSH"                 播报兜底话术里的称呼（缺省取 id）
    log_tag: "dsh"               日志「呼名/回复」前缀（缺省取 id）
    names: [dsh, 迪艾斯]          句首呼名称呼与别名
    mode: queue | command         queue=中台任务中转（宿主插件长轮询取走）；command=中台起子进程
    timeout_seconds: 60          等待上限（<120s 板子空闲断链）
    max_reply_chars: 300         播报文本上限
    # queue 模式
    source: <id>                 任务中转 source（缺省 id；须匹配 [a-z0-9_-]{1,32}）
    # command 模式
    command: ""                  可执行文件；空则 PATH → ~/.local/bin/<id>
    args: ["chat", "-q", "{prompt}", ...]   args 模板（{prompt}=用户内容+语音提示）
    yolo: true                   是否追加 yolo_flag
    yolo_flag: "--yolo"

缺省内置三个：hermes（command，本机 CLI 子进程）、dsh / workbuddy（queue，中台任务中转）。
新增一个 queue 型 agent（任何长轮询 /api/voice-task/next?source=<id> 的宿主插件）只需在
`voice_agents` 里加一段 id+names，中台代码零改动。
"""

import asyncio
import json
import os
import re
import shutil
import signal

from config.logger import setup_logging
from core.utils.voice_call import VOICE_HINT, clean_reply, match_call
from core.utils.voice_task import registry as voice_tasks

TAG = __name__
logger = setup_logging()

DEFAULT_TIMEOUT = 60
# 板子空闲 120s 断链；等待上限必须留出余量，配置再大也钳到这里（muse 评审 Minor）。
MAX_TIMEOUT_SECONDS = 110
DEFAULT_MAX_CHARS = 300
ONLY_NAME_REPLY = "我在"
EMPTY_SUFFIX = "没回话，稍后再试一次"
TIMEOUT_SUFFIX = "这次没来得及回，稍后再试一次"

_SOURCE_RE = re.compile(r"^[a-z0-9_-]{1,32}$")

DEFAULT_AGENTS = {
    "hermes": {
        "label": "Hermes",
        "log_tag": "hermes",
        "mode": "command",
        "names": [
            "hermes", "herme", "赫米斯", "赫尔墨斯", "赫密斯", "荷米斯", "赫梅斯", "小赫",
        ],
        "command": "",
        "args": ["chat", "-q", "{prompt}", "--oneshot", "-Q", "--source", "tool"],
        "yolo": True,
        "yolo_flag": "--yolo",
    },
    "dsh": {
        "label": "DSH",
        "log_tag": "dsh",
        "mode": "queue",
        "names": ["dsh", "迪艾斯", "迪埃斯", "滴艾斯", "迪艾思"],
    },
    "workbuddy": {
        "label": "WorkBuddy",
        "log_tag": "wb",
        "mode": "queue",
        "names": [
            "workbuddy", "work buddy", "work body", "work budy", "wb", "w b",
            "沃克巴迪", "沃克巴蒂", "沃克巴得",
        ],
    },
}


def _config() -> dict:
    try:
        from core.utils.cache.manager import cache_manager, CacheType

        cfg = cache_manager.get(CacheType.CONFIG, "main_config") or {}
        section = cfg.get("voice_agents", {}) or {}
        return section if isinstance(section, dict) else {}
    except Exception:
        return {}


def _names(values, fallback) -> list:
    if isinstance(values, str):
        values = [values]
    cleaned = [str(v).strip() for v in (values or []) if str(v).strip()]
    return cleaned or list(fallback or [])


def _int_setting(value, default, minimum=1):
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number >= minimum else default


def _generic_default(agent_id: str) -> dict:
    return {
        "label": agent_id,
        "log_tag": agent_id,
        "mode": "queue",
        "names": [],
        "timeout_seconds": DEFAULT_TIMEOUT,
        "max_reply_chars": DEFAULT_MAX_CHARS,
    }


def load_agents(overrides: dict | None = None) -> list:
    """合并缺省与配置，返回启用的 agent 列表（保持内置顺序 + 配置里新加的 id 顺序）。"""
    overrides = overrides if overrides is not None else _config()
    agents = []
    ids = list(DEFAULT_AGENTS.keys()) + [
        key for key in overrides.keys() if key not in DEFAULT_AGENTS
    ]
    for agent_id in ids:
        base = dict(DEFAULT_AGENTS.get(agent_id) or _generic_default(agent_id))
        raw = overrides.get(agent_id)
        if raw is False:
            continue
        if isinstance(raw, dict):
            base.update({k: v for k, v in raw.items() if v is not None})
        if base.get("enable") is False:
            continue
        mode = str(base.get("mode") or "queue").strip().lower()
        if mode not in ("queue", "command"):
            logger.bind(tag=TAG).warning(f"voice_agents.{agent_id}.mode 不支持: {mode!r}，跳过")
            continue
        names = _names(base.get("names"), DEFAULT_AGENTS.get(agent_id, {}).get("names"))
        if not names:
            logger.bind(tag=TAG).warning(f"voice_agents.{agent_id}.names 为空，跳过")
            continue
        agent = {
            "id": agent_id,
            "label": str(base.get("label") or agent_id),
            "log_tag": str(base.get("log_tag") or agent_id),
            "mode": mode,
            "names": names,
            "timeout_seconds": min(
                MAX_TIMEOUT_SECONDS,
                _int_setting(base.get("timeout_seconds"), DEFAULT_TIMEOUT),
            ),
            "max_reply_chars": _int_setting(
                base.get("max_reply_chars"), DEFAULT_MAX_CHARS
            ),
        }
        if mode == "command":
            args = base.get("args")
            if not isinstance(args, list) or not args:
                logger.bind(tag=TAG).warning(
                    f"voice_agents.{agent_id}.args 必须是含 {{prompt}} 的列表，跳过"
                )
                continue
            agent["command"] = str(base.get("command") or "").strip()
            agent["args"] = [str(a) for a in args]
            agent["yolo"] = bool(base.get("yolo", True))
            agent["yolo_flag"] = str(base.get("yolo_flag") or "--yolo")
        else:
            source = str(base.get("source") or agent_id).strip().lower()
            if not _SOURCE_RE.fullmatch(source):
                logger.bind(tag=TAG).warning(
                    f"voice_agents.{agent_id}.source 非法（须匹配 [a-z0-9_-]{{1,32}}），跳过"
                )
                continue
            agent["source"] = source
        agents.append(agent)
    return agents


def _resolve_command(agent: dict) -> str:
    configured = agent.get("command") or ""
    if configured:
        return configured
    found = shutil.which(agent["id"])
    if found:
        return found
    fallback = os.path.expanduser(f"~/.local/bin/{agent['id']}")
    return fallback if os.path.isfile(fallback) else ""


def _error_texts(agent: dict):
    label = agent["label"]
    return (
        f"{label} {EMPTY_SUFFIX}",
        f"{label} {TIMEOUT_SUFFIX}",
    )


NO_ACTIVE_SESSION_HINTS = ("没有活跃会话", "会话中途结束")


def _failure_reply(agent: dict, error: str, fallback: str) -> str:
    """宿主失败原因里有可播报的当前状况（如会话已结束）时，优先于通用兜底话术。"""
    if any(hint in error for hint in NO_ACTIVE_SESSION_HINTS):
        label = agent["label"]
        return f"{label} 没有活跃会话，请先在 {label} 里说句话"
    return fallback


def _kill_process_group(proc) -> None:
    """杀掉子进程所在进程组（子进程会派生子进程，不能只 kill 自己）。"""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


async def _ask_command(agent: dict, content: str):
    """command 模式：起一次子进程，stdout 即回答。返回 (ok, text)。"""
    empty_text, timeout_text = _error_texts(agent)
    exe = _resolve_command(agent)
    if not exe:
        logger.bind(tag=TAG).warning(
            f"找不到 {agent['id']} 可执行文件（voice_agents.{agent['id']}.command）"
        )
        return False, empty_text
    prompt = f"{content}\n\n{VOICE_HINT}"
    args = [a.replace("{prompt}", prompt) for a in agent["args"]]
    if agent["yolo"] and agent["yolo_flag"] not in args:
        args.append(agent["yolo_flag"])
    try:
        proc = await asyncio.create_subprocess_exec(
            exe, *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=os.environ.copy(),
            start_new_session=True,
        )
    except OSError as exc:
        logger.bind(tag=TAG).error(f"启动 {agent['id']} 失败: {exc}")
        return False, empty_text
    timeout = agent["timeout_seconds"]
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        _kill_process_group(proc)
        await proc.wait()
        logger.bind(tag=TAG).warning(f"{agent['log_tag']} 超时（{timeout} 秒）: {content[:80]}")
        return False, timeout_text
    except asyncio.CancelledError:
        # 外层取消（连接关闭/任务被取消）也要清掉子进程，不能留孤儿
        _kill_process_group(proc)
        raise
    if proc.returncode != 0:
        detail = (stderr or b"").decode("utf-8", "replace")[-300:]
        logger.bind(tag=TAG).error(f"{agent['log_tag']} 返回码 {proc.returncode}: {detail}")
        return False, empty_text
    reply = clean_reply((stdout or b"").decode("utf-8", "replace"), agent["max_reply_chars"])
    if not reply:
        return False, empty_text
    return True, reply


async def _ask_queue(agent: dict, content: str):
    """queue 模式：中台登记任务，等宿主插件长轮询取走并回传。返回 (ok, text)。"""
    empty_text, timeout_text = _error_texts(agent)
    prompt = f"{content}\n\n{VOICE_HINT}"
    task, future = voice_tasks.submit(agent["source"], prompt)
    task_id = task["id"]
    timeout = agent["timeout_seconds"]
    try:
        result = await asyncio.wait_for(future, timeout=timeout)
    except asyncio.TimeoutError:
        voice_tasks.discard(task_id)
        logger.bind(tag=TAG).warning(f"{agent['log_tag']} 超时（{timeout} 秒）: {content[:80]}")
        return False, timeout_text
    except asyncio.CancelledError:
        # 外层取消时把登记/在途记录一并清掉，否则该 source 会被这条残留任务楔住
        voice_tasks.discard(task_id)
        raise
    if not isinstance(result, dict) or not result.get("ok"):
        error = str((result or {}).get("error") or "") if isinstance(result, dict) else ""
        logger.bind(tag=TAG).warning(f"{agent['log_tag']} 任务失败: {error[:120]}")
        return False, _failure_reply(agent, error, empty_text)
    reply = clean_reply(str(result.get("text") or ""), agent["max_reply_chars"])
    if not reply:
        return False, empty_text
    return True, reply


def _submit(agent: dict, conn, text: str) -> None:
    from core.handle.notifyHandle import NotifyItem, notify_hub

    device_id = getattr(conn, "device_id", None)
    if not device_id:
        logger.bind(tag=TAG).warning(f"呼名 {agent['id']} 但连接没有 device_id，无法播报")
        return
    notify_hub.submit(
        NotifyItem(
            device_id=device_id,
            text=text,
            emotion="happy",
            kind="speak",
            source=f"{agent['id']}-voice",
            close_after=True,
        )
    )


def find_agent(text: str, overrides: dict | None = None):
    """在启用的 agent 里找第一个句首呼名命中的。返回 (agent, (content, only_name)) 或 None。"""
    for agent in load_agents(overrides):
        found = match_call(text, agent["names"])
        if found is not None:
            return agent, found
    return None


async def _send_pending_feedback(conn, text: str) -> None:
    """呼名命中后先给板子即时反馈（识别文本 + thinking 脸），别让用户干等最久 60 秒。

    只发 stt / llm 两条展示消息，不置 client_is_speaking：通知播报（notify_hub）仍按空闲状态排队。
    """
    ws = getattr(conn, "websocket", None)
    if ws is None:
        return
    session_id = getattr(conn, "session_id", None)
    try:
        await ws.send(json.dumps({"type": "stt", "text": text, "session_id": session_id}))
        await ws.send(
            json.dumps({"type": "llm", "emotion": "thinking", "session_id": session_id})
        )
    except Exception as exc:  # noqa: BLE001 - 即时反馈失败不影响呼名流程
        logger.bind(tag=TAG).warning(f"呼名即时反馈发送失败: {exc}")


async def maybe_handle(conn, text: str) -> bool:
    """任一启用 agent 的呼名命中即处理并返回 True；否则返回 False 交给原流程。"""
    matched = find_agent(text)
    if matched is None:
        return False
    agent, (content, only_name) = matched
    logger.bind(tag=TAG).info(
        f"呼名 {agent['log_tag']}（device={getattr(conn, 'device_id', '?')}）: "
        f"{'仅称呼' if only_name else content[:80]}"
    )
    if only_name:
        _submit(agent, conn, ONLY_NAME_REPLY)
        return True
    await _send_pending_feedback(conn, text)
    if agent["mode"] == "queue":
        ok, reply = await _ask_queue(agent, content)
    else:
        ok, reply = await _ask_command(agent, content)
    logger.bind(tag=TAG).info(f"{agent['log_tag']} 回复（ok={ok}）: {reply[:120]}")
    _submit(agent, conn, reply)
    return True
