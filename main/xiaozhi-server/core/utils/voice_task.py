"""语音呼名任务中转：内存登记表 + 长轮询（/api/voice-task/next）+ 回传（/api/voice-task/reply）。

DSH 等宿主插件只做 HTTP 客户端（不开端口）：它空闲时长轮询取任务，执行完把
最终文本 POST 回来。voice_agents._ask_queue() 在这里 submit 一条任务并等待结果 future。

约定：
- 同一 source 同一时刻最多一条在途：取走后到回传前，再有取任务请求直接返回 None。
- 等待方超时调用 discard() 清掉登记（插件后到的 reply 回 404，只记日志不重试）。
- 全部在同一事件循环里操作，不加锁。
"""

import asyncio
import time
import uuid
from collections import deque

from config.logger import setup_logging

TAG = __name__
logger = setup_logging()

MAX_WAIT_SECONDS = 25


class VoiceTaskRegistry:
    def __init__(self) -> None:
        self._pending = {}          # source -> deque[task]
        self._events = {}           # source -> asyncio.Event（有新任务时唤醒长轮询）
        self._futures = {}          # task_id -> asyncio.Future
        self._inflight = {}         # task_id -> {"source": str, "task": dict}
        self._inflight_by_source = {}  # source -> task_id

    def _event(self, source: str) -> asyncio.Event:
        event = self._events.get(source)
        if event is None:
            event = self._events[source] = asyncio.Event()
        return event

    def submit(self, source: str, text: str):
        """登记一条待取任务。返回 (task_dict, future)。"""
        source = str(source or "").strip()
        task = {
            "id": uuid.uuid4().hex,
            "text": str(text or ""),
            "created_ms": int(time.time() * 1000),
        }
        future = asyncio.get_running_loop().create_future()
        self._futures[task["id"]] = future
        self._pending.setdefault(source, deque()).append(task)
        self._event(source).set()
        logger.bind(tag=TAG).info(f"语音任务已登记 source={source} id={task['id']}")
        return task, future

    def _live_pending(self, source: str) -> deque:
        queue = self._pending.get(source)
        if not queue:
            return deque()
        live = deque()
        for task in queue:
            future = self._futures.get(task["id"])
            if future is not None and not future.done():
                live.append(task)
        self._pending[source] = live
        return live

    async def next(self, source: str, wait: float = 20.0):
        """取一条任务；最多挂起 wait 秒。无任务或已有在途任务时返回 None。"""
        source = str(source or "").strip()
        if not source:
            return None
        try:
            wait = float(wait)
        except (TypeError, ValueError):
            wait = 20.0
        wait = max(0.0, min(wait, float(MAX_WAIT_SECONDS)))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + wait
        while True:
            if source in self._inflight_by_source:
                return None
            queue = self._live_pending(source)
            if queue:
                task = queue.popleft()
                self._inflight[task["id"]] = {"source": source, "task": dict(task)}
                self._inflight_by_source[source] = task["id"]
                logger.bind(tag=TAG).info(f"语音任务已被取走 source={source} id={task['id']}")
                return dict(task)
            remaining = deadline - loop.time()
            if remaining <= 0:
                return None
            event = self._event(source)
            event.clear()
            try:
                await asyncio.wait_for(event.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                return None

    def reply(self, task_id: str, text: str = "", ok: bool = True, error: str = "") -> bool:
        """回传结果；未知或已过期任务返回 False。"""
        task_id = str(task_id or "").strip()
        entry = self._inflight.pop(task_id, None)
        if entry is None:
            return False
        source = entry["source"]
        if self._inflight_by_source.get(source) == task_id:
            self._inflight_by_source.pop(source, None)
        future = self._futures.pop(task_id, None)
        if future is not None and not future.done():
            future.set_result({"ok": bool(ok), "text": str(text or ""), "error": str(error or "")})
        logger.bind(tag=TAG).info(f"语音任务已回传 source={source} id={task_id} ok={bool(ok)}")
        return True

    def discard(self, task_id: str) -> bool:
        """等待方超时/取消时清理登记（不触碰 future 的等待状态）。"""
        task_id = str(task_id or "").strip()
        removed = False
        if self._inflight.pop(task_id, None) is not None:
            removed = True
        for source, queue in list(self._pending.items()):
            kept = deque(t for t in queue if t["id"] != task_id)
            if len(kept) != len(queue):
                self._pending[source] = kept
                removed = True
        for source, tid in list(self._inflight_by_source.items()):
            if tid == task_id:
                self._inflight_by_source.pop(source, None)
        future = self._futures.pop(task_id, None)
        if future is not None and not future.done():
            future.cancel()
        return removed


registry = VoiceTaskRegistry()
