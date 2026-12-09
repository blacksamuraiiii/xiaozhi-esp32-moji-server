"""极简健康记录：记最近 LLM/TTS 调用的成败，供唤醒回复按状态选句。

只用标准库（time、threading），不依赖 core 内其他模块，防循环导入。
调用方只在 LLM/TTS 实际调用处加一行 report_*，不改调用链。

规则：
  - 成功立即清掉该提供方的错误记录。
  - 失败记下时间戳与“是不是连接类错误”；超过 HEALTH_TTL_SECONDS（300 秒）
    未更新则过期（当作已恢复，避免一次旧失败永远报挂）。
  - get_status()：
      两边最近都失败且都是连接类错误 -> network_down（大概率断网）；
      仅 LLM 最近失败 -> llm_down；
      仅 TTS 最近失败 -> tts_down；
      否则 healthy。
    两边都失败但不全是连接类错误时，优先报 llm_down（LLM 是对话的大脑）。
  - 没有任何最近调用记录时默认 healthy（刚启动、还没调过，不谎报故障）。
"""

import threading
import time

# 错误记录过期时间（秒）：一次失败若 5 分钟内没再出现，就当它已恢复。
HEALTH_TTL_SECONDS = 300

# 连接类错误的特征（异常类型名或消息片段）。命中即判定为“连不上”，
# 用于区分“网络断了”（两边都连不上）和“某一方服务本身挂了”（如 401、配额耗尽）。
_CONNECTION_HINTS = (
    "ClientConnectorError",
    "ConnectError",
    "TimeoutError",
    "gaierror",
    "ConnectionError",
    "APIConnectionError",
    "Connection refused",
    "Connection reset",
    "Connection aborted",
    "Network is unreachable",
    "Temporary failure in name resolution",
    "Name or service not known",
    "timed out",
    "DNS",
)

_lock = threading.Lock()
_llm_error = None  # (monotonic 时间戳, 是否连接类错误) 或 None
_tts_error = None


def _is_connection_error(exc) -> bool:
    if exc is None:
        return False
    haystack = f"{type(exc).__name__} {exc}"
    return any(hint in haystack for hint in _CONNECTION_HINTS)


def report_llm_ok() -> None:
    """最近一次 LLM 调用成功，清掉 LLM 的错误记录。"""
    global _llm_error
    with _lock:
        _llm_error = None


def report_llm_error(exc) -> None:
    """最近一次 LLM 调用失败，记下时间与错误类型。"""
    global _llm_error
    with _lock:
        _llm_error = (time.monotonic(), _is_connection_error(exc))


def report_tts_ok() -> None:
    """最近一次 TTS 调用成功，清掉 TTS 的错误记录。"""
    global _tts_error
    with _lock:
        _tts_error = None


def report_tts_error(exc) -> None:
    """最近一次 TTS 调用失败，记下时间与错误类型。"""
    global _tts_error
    with _lock:
        _tts_error = (time.monotonic(), _is_connection_error(exc))


def get_status() -> str:
    """返回 healthy / network_down / llm_down / tts_down 之一。"""
    now = time.monotonic()
    with _lock:
        llm = _llm_error
        tts = _tts_error

    def _fresh(record):
        return record is not None and (now - record[0]) <= HEALTH_TTL_SECONDS

    llm_bad = _fresh(llm)
    tts_bad = _fresh(tts)
    if llm_bad and tts_bad:
        if llm[1] and tts[1]:
            return "network_down"
        return "llm_down"
    if llm_bad:
        return "llm_down"
    if tts_bad:
        return "tts_down"
    return "healthy"
