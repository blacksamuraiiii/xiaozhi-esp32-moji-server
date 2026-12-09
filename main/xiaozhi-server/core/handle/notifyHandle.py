"""Message hub: an HTTP push becomes a face plus a spoken sentence on one board.

Both agents (Hermes in WSL, DSH on Windows) post to POST /api/notify; this module owns
the part that has to be serialised, because the xiaozhi protocol does not tolerate two
producers on one connection:

* one worker, FIFO. Two pushes never interleave their audio.
* `sentence_id` is the turn identity: sendAudioMessage (and the TTS worker) silently drop
  audio whose sentence_id differs from conn.sentence_id, so a notification mints its own
  id and takes the connection over for its duration. Sending it in the middle of a
  conversation would therefore *silently* kill that conversation's remaining audio -
  hence the idle wait below, which is a correctness requirement, not politeness.
* `client_is_speaking` alone does NOT protect a notification from barge-in: upstream
  aborts whenever the user speaks while it is True. The worker therefore switches
  `client_listen_mode` to "manual" for the duration of the notification (plan S3 rule 4)
  and restores it afterwards.
* `calling` / `close_after_chat` are honoured because they change what the stop message
  means (a call keeps the channel open; a pending close disconnects after the sentence).

A pushed notification is not fire-and-forget: a board that is offline or busy gets the
item re-queued (bounded retries, TTL) instead of silently dropped, and the LAST-sentence
close in sendAudioHandle consults `pending` before hanging up, so back-to-back pushes
reuse one connection instead of racing a 14 s reconnect.

Silent pushes use the firmware's `alert` message: face + text, no audio, no TTS.
"""

import asyncio
import json
import os
import shutil
import subprocess
import time
import uuid
import hashlib
from typing import Optional

from config.logger import setup_logging
from core.device_registry import registry
from core.handle.intentHandler import speak_txt
from core.handle.sendAudioHandle import send_tts_message
from core.handle.sendAudioHandle import sendAudioMessage
from core.utils.dialogue import Message
from core.utils.util import audio_to_data
from core.providers.tts.dto.dto import SentenceType

TAG = __name__

# 固定话术的本地缓存音频：hook 推送是高频固定文本，预生成 wav 免去每次 EdgeTTS
# 现合成（零延迟、零外呼）。键必须与 hook-notify.sh 发送的 text 完全一致。
FIXED_NOTIFY_AUDIO = {
    "Hermes 任务已完成": "config/assets/hook_notify_done.wav",
    "Hermes 需要你授权": "config/assets/hook_notify_approval.wav",
    "Hermes 需要你做出选择": "config/assets/hook_notify_clarify.wav",
    # DSH（Windows 侧 agent/DSH 插件）的三句；文本必须与插件 texts.* 逐字一致。
    "DSH任务已完成": "config/assets/dsh_notify_done.wav",
    "DSH需要你授权": "config/assets/dsh_notify_approval.wav",
    "DSH需要你做出选择": "config/assets/dsh_notify_clarify.wav",
    # WorkBuddy（Windows 侧 agent/WorkBuddy 插件）的三句；文本必须与 notify.mjs 的 EVENTS.*.text 逐字一致。
    "WorkBuddy任务已完成": "config/assets/workbuddy_notify_done.wav",
    "WorkBuddy需要你授权": "config/assets/workbuddy_notify_approval.wav",
    "WorkBuddy需要你做出选择": "config/assets/workbuddy_notify_clarify.wav",
}

QUEUE_DEPTH = 64
# 提醒讲究实时性：过期不如不发。忙时最多等 60 秒；离线只重试 2 次（每次 5 秒）；
# 排队超过 2 分钟一律丢弃，丢弃计入 failed 并写日志。
IDLE_WAIT_SECONDS = 60
SPEAK_TIMEOUT_SECONDS = 120
IDLE_POLL_SECONDS = 0.2
OFFLINE_RETRY_DELAY = 5.0
MAX_ATTEMPTS = 2
ITEM_TTL_SECONDS = 120

# 上面 6 个队列策略常量是默认值；面板（tools/admin/）把改动写进
# data/.config.admin.yaml 的 notify_hub 一节，load_config 合并后进全局缓存，
# 这里每次用时读缓存、没有配置就用默认值（向后兼容，手改 YAML 越界也回默认值）。


def _as_int(value, default, minimum=None, maximum=None):
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    if minimum is not None and number < minimum:
        return default
    if maximum is not None and number > maximum:
        return default
    return number


def _as_float(value, default, minimum=None):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if minimum is not None and number < minimum:
        return default
    return number


def _notify_hub_config():
    """读全局配置里的 notify_hub 一节。读不到（配置未加载、YAML 出错）返回空 dict。"""
    try:
        from core.utils.cache.manager import cache_manager, CacheType

        cfg = cache_manager.get(CacheType.CONFIG, "main_config") or {}
        hub = cfg.get("notify_hub", {}) or {}
        return hub if isinstance(hub, dict) else {}
    except Exception:
        return {}


def _notify_settings():
    """队列策略：优先用面板配置，没有就用模块默认值。"""
    hub = _notify_hub_config()
    return {
        "queue_depth": _as_int(hub.get("queue_depth"), QUEUE_DEPTH, minimum=1),
        "item_ttl_seconds": _as_int(
            hub.get("item_ttl_seconds"), ITEM_TTL_SECONDS, minimum=1
        ),
        "offline_retry_delay": _as_float(
            hub.get("offline_retry_delay"), OFFLINE_RETRY_DELAY, minimum=0
        ),
        "max_attempts": _as_int(
            hub.get("max_attempts"), MAX_ATTEMPTS, minimum=0, maximum=10
        ),
        "idle_wait_seconds": _as_int(
            hub.get("idle_wait_seconds"), IDLE_WAIT_SECONDS, minimum=0
        ),
        "speak_timeout_seconds": _as_int(
            hub.get("speak_timeout_seconds"), SPEAK_TIMEOUT_SECONDS, minimum=1
        ),
    }


def _fixed_notify_audio():
    """固定话术音频映射：面板配置（notify_hub.fixed_notify_audio）覆盖内置默认值。

    文本键只读（面板不让改），这里只接受“换 wav 路径”；面板不会发未知键，
    即便手改 YAML 发了未知键也会被采纳（与 hook 文本一致即生效），不静默丢弃。
    """
    merged = dict(FIXED_NOTIFY_AUDIO)
    override = _notify_hub_config().get("fixed_notify_audio", {}) or {}
    if isinstance(override, dict):
        for key, value in override.items():
            if isinstance(key, str) and isinstance(value, str) and value.strip():
                merged[key] = value
    return merged


# 拼接模式的默认音频：3 条动作 + 每个 agent 一条名字。
# 预生成量 n+3，而不是 n×3；组合音频在首次命中时用 ffmpeg 拼一条并缓存。
NOTIFY_COMBO_DEFAULTS = {
    "agents": {
        "Hermes": "config/assets/name_hermes.wav",
        "DSH": "config/assets/name_dsh.wav",
        "WorkBuddy": "config/assets/name_workbuddy.wav",
    },
    "actions": {
        "任务已完成": "config/assets/action_done.wav",
        "需要你授权": "config/assets/action_approval.wav",
        "需要你做出选择": "config/assets/action_clarify.wav",
    },
}


def _notify_combo_config():
    """返回 (agents, actions)：面板配置覆盖内置默认，空/非字符串值忽略。"""
    cfg = _notify_hub_config().get("fixed_notify", {}) or {}
    agents = dict(NOTIFY_COMBO_DEFAULTS["agents"])
    actions = dict(NOTIFY_COMBO_DEFAULTS["actions"])
    if isinstance(cfg.get("agents"), dict):
        for key, value in cfg["agents"].items():
            if isinstance(key, str) and isinstance(value, str) and value.strip():
                agents[key] = value
    if isinstance(cfg.get("actions"), dict):
        for key, value in cfg["actions"].items():
            if isinstance(key, str) and isinstance(value, str) and value.strip():
                actions[key] = value
    return agents, actions


def _resolve_combo(text):
    """「Hermes 任务已完成」→ (agent 音频, 动作音频)；不匹配返回 None。

    文本照 hook 原样：Hermes 三条带空格，DSH/WorkBuddy 不带；按 agent 名前缀
    （最长优先）切，剩余部分 strip 后查动作表，不靠空格硬拆。
    """
    agents, actions = _notify_combo_config()
    for name in sorted(agents, key=len, reverse=True):
        if text.startswith(name):
            action = actions.get(text[len(name):].strip())
            if action:
                return agents[name], action
    return None


def _combo_cache_path(first, second):
    # v2：拼接前裁掉两段首尾静音（EdgeTTS 每段自带约 0.2 s 开头、0.55 s 结尾静音，
    # 直接 concat 会留 0.7 s 空洞）。版本号进键，升级后不再命中旧缓存。
    key = hashlib.md5(f"v2|{first}|{second}".encode("utf-8")).hexdigest()[:12]
    return os.path.join("config", "assets", f"combo_{key}.wav")


def _concat_wavs(first, second, out_path):
    """ffmpeg 把两段 wav 拼成一条：各自裁掉首尾静音后再 concat。

    silenceremove 裁开头，areverse 两次裁结尾；阈值 -45 dB 保留自然尾音。
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    trim = "silenceremove=start_periods=1:start_threshold=-45dB"
    filter_complex = (
        f"[0:a]{trim},areverse,{trim},areverse[a];"
        f"[1:a]{trim},areverse,{trim},areverse[b];"
        f"[a][b]concat=n=2:v=0:a=1[out]"
    )
    try:
        result = subprocess.run(
            [
                ffmpeg, "-y", "-loglevel", "error",
                "-i", first, "-i", second,
                "-filter_complex", filter_complex,
                "-map", "[out]", out_path,
            ],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and os.path.isfile(out_path)


def _looks_like_combo(text):
    """文本里出现已配置的 agent 名或动作句 → 本应是拼接话术，便于失配时告警。"""
    agents, actions = _notify_combo_config()
    return any(name in text for name in agents) or any(action in text for action in actions)


def _combo_audio_for(text):
    """组合音频路径：缓存命中直接返回，未命中先拼再返回；失败返回 None。"""
    pair = _resolve_combo(text)
    if not pair:
        return None
    out_path = _combo_cache_path(pair[0], pair[1])
    if os.path.isfile(out_path):
        return out_path
    if _concat_wavs(pair[0], pair[1], out_path):
        return out_path
    return None

# Names the firmware's emoji collection carries (28): the 16 EMOJI_MAP values plus the
# status faces. An unknown name makes the board keep the previous face without a word of
# error, so the API rejects it instead of letting a typo look like a firmware bug.
KNOWN_EMOTIONS = {
    "funny", "crying", "angry", "sad", "loving", "surprised", "shocked", "thinking",
    "relaxed", "sleepy", "silly", "confused", "neutral", "happy", "laughing",
    "embarrassed", "winking", "cool", "delicious", "kissy", "confident",
    # status faces
    "listening", "speaking", "connecting", "disconnected", "hi", "bored", "excited",
}

KINDS = {"speak", "silent"}


class NotifyItem:
    __slots__ = (
        "device_id", "text", "emotion", "kind", "source",
        "close_after", "enqueued_at", "attempts",
    )

    def __init__(
        self,
        device_id: str,
        text: str,
        emotion: str,
        kind: str,
        source: str = "",
        close_after: bool = True,
    ):
        self.device_id = device_id
        self.text = text
        self.emotion = emotion
        self.kind = kind
        self.source = source
        # 说完是否断链。默认保持 v0.1 的单次会话行为；提问类提醒可传 False 继续听。
        self.close_after = close_after
        self.enqueued_at = 0.0
        self.attempts = 0

    def same_push(self, other: "NotifyItem") -> bool:
        return (
            self.device_id == other.device_id
            and self.text == other.text
            and self.emotion == other.emotion
            and self.kind == other.kind
        )

    def expired(self) -> bool:
        return (
            self.enqueued_at > 0
            and time.monotonic() - self.enqueued_at
            > _notify_settings()["item_ttl_seconds"]
        )


def is_idle(conn) -> bool:
    """True when nothing of the board's own turn is in flight."""
    if getattr(conn, "calling", False) or getattr(conn, "close_after_chat", False):
        return False
    if getattr(conn, "client_is_speaking", False):
        return False
    tts = getattr(conn, "tts", None)
    if tts is None:
        return False
    if not tts.tts_text_queue.empty() or not tts.tts_audio_queue.empty():
        return False
    return True


class NotifyHub:
    def __init__(self) -> None:
        # 队列深度取面板配置（启动时配置已加载进缓存）；未配置用默认值 64。
        self._queue: asyncio.Queue = asyncio.Queue(
            maxsize=_notify_settings()["queue_depth"]
        )
        self._worker: Optional[asyncio.Task] = None
        self._inflight: Optional[NotifyItem] = None
        # 正在等板子空闲的条目。它已出队（不在 _queue 里），但下一条要说的话就是它——
        # 对话收尾判断“后面还有没有要说的”必须把它算上，否则会提前断链把它赶去重连。
        self._waiting: Optional[NotifyItem] = None
        self._failed = 0
        self._logger = setup_logging()

    def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="notify-hub")
            self._logger.bind(tag=TAG).info(
                "通知中台已启动（队列深度 {}）", _notify_settings()["queue_depth"]
            )

    def submit(self, item: NotifyItem) -> bool:
        if not item.enqueued_at:
            item.enqueued_at = time.monotonic()
        # 去重（计划 F3 / fusion msg_uid 思路）：同一设备、同一句话已在队里或正在说，
        # 就不再排一遍——hook 重复触发或两边同时推同一件事时板子不该说两遍。
        duplicate = self._inflight is not None and self._inflight.same_push(item)
        if not duplicate:
            for queued in tuple(getattr(self._queue, "_queue", ())):  # 待处理条目快照
                if queued.same_push(item):
                    duplicate = True
                    break
        if duplicate:
            self._logger.bind(tag=TAG).info(
                f"重复通知，忽略（设备 {item.device_id}）: {item.text}"
            )
            return False

        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull:
            try:
                dropped = self._queue.get_nowait()
                self._queue.task_done()
                self._logger.bind(tag=TAG).warning(
                    f"通知队列已满，丢弃最旧的一条（设备 {dropped.device_id}）: {dropped.text}"
                )
            except asyncio.QueueEmpty:
                pass
            self._queue.put_nowait(item)
        return True

    def _requeue_later(self, item: NotifyItem, reason: str) -> None:
        """把条目延后重排，不阻塞其它设备的通知。"""
        settings = _notify_settings()
        item.attempts += 1
        self._logger.bind(tag=TAG).warning(
            f"{reason}，{settings['offline_retry_delay']:.0f} 秒后重排"
            f"（第 {item.attempts}/{settings['max_attempts']} 次，设备 {item.device_id}）: {item.text}"
        )

        async def _later() -> None:
            await asyncio.sleep(settings["offline_retry_delay"])
            self.submit(item)

        asyncio.create_task(_later(), name="notify-retry")

    def _drop(self, item: NotifyItem, reason: str) -> None:
        self._failed += 1
        self._logger.bind(tag=TAG).warning(
            f"{reason}，丢弃通知（设备 {item.device_id}）: {item.text}"
        )

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    @property
    def failed(self) -> int:
        """启动以来没能送达的条数（过期/重试耗尽/发送失败），给 /api/sessions 排障用。"""
        return self._failed

    def pending_for(self, device_id: Optional[str]) -> int:
        """某台设备在队里还有几条（断链判断只看本设备的，别被别的设备拖住）。"""
        if not device_id:
            return 0
        return sum(
            1
            for queued in tuple(getattr(self._queue, "_queue", ()))
            if queued.device_id == device_id
        )

    def will_speak_for(self, device_id: Optional[str]) -> int:
        """本设备“接下来还要说几条”：排队数 + 正在等它空闲的那一条。

        收尾断链要用这个而不是 pending：忙时通知已出队、正在 _wait_idle 里等，
        pending 为 0 会骗得对话结束时立刻断链。
        """
        count = self.pending_for(device_id)
        if (self._waiting is not None and device_id
                and self._waiting.device_id == device_id):
            count += 1
        return count

    async def _run(self) -> None:
        while True:
            item = await self._queue.get()
            self._inflight = item
            try:
                await self._handle(item)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad push must not kill the worker
                self._logger.bind(tag=TAG).error(
                    f"推送失败（设备 {item.device_id}）: {exc}"
                )
            finally:
                self._inflight = None
                self._queue.task_done()

    async def _handle(self, item: NotifyItem) -> None:
        settings = _notify_settings()
        if item.expired():
            self._drop(item, f"排队超过 {settings['item_ttl_seconds'] // 60} 分钟已过期")
            return

        conn = registry.get(item.device_id)
        if conn is None:
            if item.attempts < settings["max_attempts"]:
                self._requeue_later(item, "设备不在线")
            else:
                self._drop(item, f"设备离线且已重试 {settings['max_attempts']} 次")
            return

        if item.kind == "silent":
            await self._alert(conn, item)
            return

        if not await self._wait_idle(item):
            if item.attempts < settings["max_attempts"]:
                self._requeue_later(item, "设备一直忙或排队期间断开")
            else:
                self._drop(item, f"设备持续忙/断开且已重试 {settings['max_attempts']} 次")
            return

        conn = registry.get(item.device_id)
        if conn is None:
            self._drop(item, "准备发送时设备已断开")
            return

        if not await self._speak(conn, item):
            if item.attempts < settings["max_attempts"]:
                self._requeue_later(item, "发送失败")
            else:
                self._drop(item, f"发送失败且已重试 {settings['max_attempts']} 次")

    async def _wait_idle(self, item: NotifyItem) -> bool:
        self._waiting = item
        try:
            return await self._wait_idle_loop(item)
        finally:
            self._waiting = None

    async def _wait_idle_loop(self, item: NotifyItem) -> bool:
        idle_wait = _notify_settings()["idle_wait_seconds"]
        deadline = time.monotonic() + idle_wait
        announced = False
        while time.monotonic() < deadline:
            conn = registry.get(item.device_id)
            if conn is None:
                # 单次会话模式下板子每轮之后都断链，等待窗口里断开是常态：
                # 返回 False 让调用方把条目重排，而不是当作“设备忙”丢提醒。
                return False
            if is_idle(conn):
                return True
            if not announced:
                announced = True
                self._logger.bind(tag=TAG).info(
                    f"设备 {item.device_id} 正忙，通知排队等待（最多 {idle_wait} 秒）"
                )
            await asyncio.sleep(IDLE_POLL_SECONDS)
        self._logger.bind(tag=TAG).warning(
            f"设备 {item.device_id} 忙了 {idle_wait} 秒仍未空闲"
        )
        return False

    async def _speak(self, conn, item: NotifyItem) -> bool:
        # 威胁模型是“用户随口一句话把提醒打断并吞掉剩下半句”：上游的打断条件是
        # client_is_speaking 且 listen_mode != manual，所以说话期间切 manual，
        # 说完在 finally 里恢复（计划 S3 规则 4）。
        prev_mode = getattr(conn, "client_listen_mode", "auto")
        conn.client_listen_mode = "manual"
        # 标记“正在播通知”：receiveAudioHandle 见到它就丢掉麦克风结果，连新一轮对话都不
        # 起——只切 manual 只挡得住 abort，挡不住“识别出新问题→chat() 换 sentence_id→
        # 提醒剩余音频被当旧句子丢掉”。
        conn.notify_speaking = True
        try:
            # New turn identity: the previous one may still be referenced by a dying TTS
            # worker, and reusing it makes the worker drop this sentence's audio.
            conn.sentence_id = str(uuid.uuid4().hex)
            conn.client_abort = False

            await conn.websocket.send(
                json.dumps(
                    {
                        "type": "llm",
                        "emotion": item.emotion,
                        "session_id": conn.session_id,
                    }
                )
            )
            self._logger.bind(tag=TAG).info(
                f"推送说话（{item.source or 'api'}）-> {item.emotion}: {item.text}"
            )
            conn.client_is_speaking = True
            # 通知播完即断链（默认）：设备 tts stop 后停在 listening（麦克风开着挂 120 秒），
            # 每推一条就留一个敞开的聆听态。置 close_after_chat 让 LAST 收尾时
            # stop+close，设备回 standby 等下一次唤醒。sendAudioHandle 的 LAST 收尾
            # 会先看队列：后面还有排队的提醒就不停不断链，省掉 14 秒重连。
            conn.close_after_chat = bool(item.close_after)
            # An idle board is not in Speaking yet: the firmware enters it on `tts start`
            # (application.cc), and drops audio that arrives in any other state. The normal
            # conversation path sends this via send_stt_message, which a push never calls.
            await send_tts_message(conn, "start")

            # 固定话术命中缓存：直发预生成音频，跳过 EdgeTTS 现合成。
            # 缓存 miss/文件损坏不是错误，只是慢一点——回落实时合成，别毒化连接。
            # 拼接模式优先：3 条动作 + n 条 agent 名，首次命中拼一条并缓存；
            # 整条文本映射（旧 9 条）作为回退。
            cached_audio = await asyncio.to_thread(_combo_audio_for, item.text)
            if not cached_audio:
                cached_audio = _fixed_notify_audio().get(item.text)
            if not cached_audio and _looks_like_combo(item.text):
                # hook 改了文案、或面板改了 agent/动作表 → 静默回落实时 TTS。
                # 打一条 WARN 带原文，方便对照 hook 文本排查失配。
                self._logger.bind(tag=TAG).warning(
                    f"通知文本未命中固定话术（组合与整句都未命中），回落实时 TTS：{item.text!r}"
                )
            if cached_audio and await self._speak_cached(conn, item, cached_audio):
                conn.client_is_speaking = False
                return True

            speak_txt(conn, item.text)
            await self._wait_spoken(conn, item)
            return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - 失败要清理，不能把连接留在 Speaking
            self._logger.bind(tag=TAG).error(
                f"推送发送失败（设备 {item.device_id}）: {exc}；通知内容: {item.text}"
            )
            await self._cleanup_failed_speak(conn)
            return False
        finally:
            conn.client_listen_mode = prev_mode
            conn.notify_speaking = False

    async def _speak_cached(self, conn, item: NotifyItem, path: str) -> bool:
        try:
            opus_packets = await audio_to_data(
                path,
                use_cache=True,
                sample_rate=getattr(conn, "sample_rate", 24000),
            )
        except Exception as exc:  # FileNotFoundError / 损坏的 wav 都走回落
            self._logger.bind(tag=TAG).warning(
                f"固定话术缓存不可用（{path}: {exc}），回落到实时合成: {item.text}"
            )
            return False
        self._logger.bind(tag=TAG).info(f"固定话术走本地缓存: {item.text}")
        conn.dialogue.put(Message(role="assistant", content=item.text))
        await sendAudioMessage(conn, SentenceType.FIRST, opus_packets, item.text)
        await sendAudioMessage(conn, SentenceType.LAST, [], None)
        return True

    async def _cleanup_failed_speak(self, conn) -> None:
        """异常路径：复位服务端状态，尽量让板子退出 Speaking，否则整条链被毒化。"""
        conn.clearSpeakStatus()
        conn.close_after_chat = False
        try:
            await send_tts_message(conn, "stop", None)
        except Exception:  # noqa: BLE001 - 连接本身可能已经坏了
            pass
        # 板子只认断线自愈：卡在 Speaking 的板子等到 relay 踢醒重连才会恢复。
        try:
            await conn.close()
        except Exception:  # noqa: BLE001
            pass

    async def _wait_spoken(self, conn, item: NotifyItem) -> None:
        deadline = time.monotonic() + _notify_settings()["speak_timeout_seconds"]
        while time.monotonic() < deadline:
            if not getattr(conn, "client_is_speaking", False):
                return
            await asyncio.sleep(IDLE_POLL_SECONDS)
        self._logger.bind(tag=TAG).warning(
            f"设备 {item.device_id} 说话超时，强制复位说话状态"
        )
        conn.clearSpeakStatus()

    async def _alert(self, conn, item: NotifyItem) -> None:
        conn.client_abort = False
        await conn.websocket.send(
            json.dumps(
                {
                    "type": "alert",
                    "status": "通知",
                    "message": item.text,
                    "emotion": item.emotion,
                }
            )
        )
        self._logger.bind(tag=TAG).info(
            f"推送无声提醒（{item.source or 'api'}）-> {item.emotion}: {item.text}"
        )


notify_hub = NotifyHub()
