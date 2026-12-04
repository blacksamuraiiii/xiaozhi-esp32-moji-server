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
* `client_is_speaking` stays True while the notification speaks. The server otherwise
  treats the microphone as an idle user and a stray word can abort the reminder.
* `calling` / `close_after_chat` are honoured because they change what the stop message
  means (a call keeps the channel open; a pending close disconnects after the sentence).

Silent pushes use the firmware's `alert` message: face + text, no audio, no TTS.
"""

import asyncio
import json
import time
import uuid
from typing import Optional

from config.logger import setup_logging
from core.device_registry import registry
from core.handle.intentHandler import speak_txt
from core.handle.sendAudioHandle import send_tts_message

TAG = __name__

QUEUE_DEPTH = 64
IDLE_WAIT_SECONDS = 120
SPEAK_TIMEOUT_SECONDS = 120
IDLE_POLL_SECONDS = 0.2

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
    __slots__ = ("device_id", "text", "emotion", "kind", "source")

    def __init__(self, device_id: str, text: str, emotion: str, kind: str, source: str = ""):
        self.device_id = device_id
        self.text = text
        self.emotion = emotion
        self.kind = kind
        self.source = source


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
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=QUEUE_DEPTH)
        self._worker: Optional[asyncio.Task] = None
        self._logger = setup_logging()

    def start(self) -> None:
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run(), name="notify-hub")
            self._logger.bind(tag=TAG).info("通知中台已启动（队列深度 {}）", QUEUE_DEPTH)

    def submit(self, item: NotifyItem) -> bool:
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull:
            self._logger.bind(tag=TAG).warning(
                "通知队列已满，丢弃最旧的一条（设备 %s）", item.device_id
            )
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except asyncio.QueueEmpty:
                pass
            self._queue.put_nowait(item)
        return True

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    async def _run(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                await self._handle(item)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad push must not kill the worker
                self._logger.bind(tag=TAG).error(
                    "推送失败（设备 %s）: %s", item.device_id, exc
                )
            finally:
                self._queue.task_done()

    async def _handle(self, item: NotifyItem) -> None:
        conn = registry.get(item.device_id)
        if conn is None:
            self._logger.bind(tag=TAG).warning(
                "设备 %s 不在线，丢弃通知: %s", item.device_id, item.text
            )
            return

        if item.kind == "silent":
            await self._alert(conn, item)
            return

        if not await self._wait_idle(conn, item):
            return
        await self._speak(conn, item)

    async def _wait_idle(self, conn, item: NotifyItem) -> bool:
        deadline = time.monotonic() + IDLE_WAIT_SECONDS
        announced = False
        while time.monotonic() < deadline:
            if registry.get(item.device_id) is not conn:
                self._logger.bind(tag=TAG).warning(
                    "设备 %s 在排队期间断开，丢弃通知", item.device_id
                )
                return False
            if is_idle(conn):
                return True
            if not announced:
                announced = True
                self._logger.bind(tag=TAG).info(
                    "设备 %s 正忙，通知排队等待（最多 %d 秒）", item.device_id,
                    IDLE_WAIT_SECONDS,
                )
            await asyncio.sleep(IDLE_POLL_SECONDS)
        self._logger.bind(tag=TAG).warning(
            "设备 %s 忙了 %d 秒仍未空闲，丢弃通知: %s", item.device_id,
            IDLE_WAIT_SECONDS, item.text,
        )
        return False

    async def _speak(self, conn, item: NotifyItem) -> None:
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
            "推送说话（%s）-> %s: %s", item.source or "api", item.emotion, item.text
        )
        conn.client_is_speaking = True
        # An idle board is not in Speaking yet: the firmware enters it on `tts start`
        # (application.cc), and drops audio that arrives in any other state. The normal
        # conversation path sends this via send_stt_message, which a push never calls.
        await send_tts_message(conn, "start")
        speak_txt(conn, item.text)
        await self._wait_spoken(conn, item)

    async def _wait_spoken(self, conn, item: NotifyItem) -> None:
        deadline = time.monotonic() + SPEAK_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if not getattr(conn, "client_is_speaking", False):
                return
            await asyncio.sleep(IDLE_POLL_SECONDS)
        self._logger.bind(tag=TAG).warning(
            "设备 %s 说话超时，强制复位说话状态", item.device_id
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
            "推送无声提醒（%s）-> %s: %s", item.source or "api", item.emotion, item.text
        )


notify_hub = NotifyHub()
