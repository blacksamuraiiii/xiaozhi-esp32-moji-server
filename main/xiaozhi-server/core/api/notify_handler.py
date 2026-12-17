"""HTTP face of the message hub: POST /api/notify and GET /api/sessions.

Auth is a shared key in `X-Notify-Key`, compared to `server.auth_key` - the same key the
websocket side already uses, so there is no third credential to distribute. `auth_key`
must be pinned in data/.config.yaml: app.py fills it with a fresh uuid4 on every start
when it is missing, which would silently invalidate every hook.
"""

import hmac
import json
import re

from aiohttp import web

from core.api.base_handler import BaseHandler
from core.device_registry import registry
from core.handle.notifyHandle import (
    KINDS,
    KNOWN_EMOTIONS,
    NotifyItem,
    notify_hub,
)
from core.utils.voice_task import MAX_WAIT_SECONDS, registry as voice_task_registry

TAG = __name__

MAX_TEXT_LENGTH = 500


class NotifyHandler(BaseHandler):
    def __init__(self, config: dict):
        super().__init__(config)
        self.notify_key = config["server"].get("auth_key", "")

    def _authorized(self, request) -> bool:
        if not self.notify_key:
            # Without a pinned key the endpoint would accept anything; refusing is the only
            # safe reading of "no key configured".
            return False
        supplied = request.headers.get("X-Notify-Key", "")
        return bool(supplied) and hmac.compare_digest(supplied, self.notify_key)

    def _error(self, status: int, message: str) -> web.Response:
        return web.Response(
            text=json.dumps({"ok": False, "error": message}, ensure_ascii=False),
            content_type="application/json",
            status=status,
        )

    async def handle_notify(self, request):
        if not self.notify_key:
            return self._error(503, "server.auth_key 未配置：请在 data/.config.yaml 中固定它")
        if not self._authorized(request):
            return self._error(401, "X-Notify-Key 无效")

        try:
            payload = await request.json()
        except (json.JSONDecodeError, ValueError):
            return self._error(400, "请求体必须是 JSON")
        if not isinstance(payload, dict):
            return self._error(400, "请求体必须是 JSON 对象")

        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return self._error(400, "text 不能为空")
        text = text.strip()
        if len(text) > MAX_TEXT_LENGTH:
            return self._error(400, f"text 超过 {MAX_TEXT_LENGTH} 字")

        emotion = payload.get("emotion", "neutral")
        if not isinstance(emotion, str):
            return self._error(400, "emotion 必须是字符串")
        if emotion not in KNOWN_EMOTIONS:
            return self._error(400, f"未知表情 {emotion!r}")

        kind = payload.get("kind", "speak")
        if not isinstance(kind, str):
            return self._error(400, "kind 必须是字符串")
        if kind not in KINDS:
            return self._error(400, f"kind 只能是 {sorted(KINDS)}")

        close_after = payload.get("close_after", True)
        if not isinstance(close_after, bool):
            return self._error(400, "close_after 必须是布尔值")

        device_id = payload.get("device_id")
        if device_id is not None and not isinstance(device_id, str):
            return self._error(400, "device_id 必须是字符串")
        online = registry.ids()
        if not device_id:
            if len(online) == 1:
                device_id = online[0]
            elif not online:
                return self._error(404, "没有设备在线")
            else:
                return self._error(400, "多台设备在线时必须指定 device_id")
        if registry.get(device_id) is None:
            return self._error(404, f"设备 {device_id} 不在线")

        notify_hub.submit(
            NotifyItem(
                device_id=device_id,
                text=text,
                emotion=emotion,
                kind=kind,
                source=str(payload.get("source") or ""),
                close_after=close_after,
            )
        )
        self.logger.bind(tag=TAG).info(
            f"收到推送（{payload.get('source') or 'api'}）设备={device_id} 类型={kind} 表情={emotion}: {text}"
        )
        return web.Response(
            text=json.dumps(
                {
                    "ok": True,
                    "device_id": device_id,
                    "kind": kind,
                    "emotion": emotion,
                    "pending": notify_hub.pending,
                },
                ensure_ascii=False,
            ),
            content_type="application/json",
            status=202,
        )

    async def handle_sessions(self, request):
        if not self.notify_key:
            return self._error(503, "server.auth_key 未配置")
        if not self._authorized(request):
            return self._error(401, "X-Notify-Key 无效")
        return web.Response(
            text=json.dumps(
                {"ok": True, "devices": registry.snapshot(), "pending": notify_hub.pending,
                 "failed": notify_hub.failed},
                ensure_ascii=False,
            ),
            content_type="application/json",
        )

    # ── 语音呼名任务中转（DSH 等宿主插件长轮询取任务 / 回传回答） ──

    async def handle_voice_task_next(self, request):
        if not self.notify_key:
            return self._error(503, "server.auth_key 未配置：请在 data/.config.yaml 中固定它")
        if not self._authorized(request):
            return self._error(401, "X-Notify-Key 无效")
        source = str(request.query.get("source", "")).strip().lower()
        if not source:
            return self._error(400, "source 不能为空")
        if not re.fullmatch(r"[a-z0-9_-]{1,32}", source):
            return self._error(400, "source 只允许小写字母、数字、下划线、横线，长度 1-32")
        raw_wait = request.query.get("wait", "20")
        try:
            wait = float(raw_wait)
        except (TypeError, ValueError):
            wait = 20.0
        wait = max(1.0, min(wait, float(MAX_WAIT_SECONDS)))
        task = await voice_task_registry.next(source, wait)
        return web.Response(
            text=json.dumps({"ok": True, "task": task}, ensure_ascii=False),
            content_type="application/json",
        )

    async def handle_voice_task_reply(self, request):
        if not self.notify_key:
            return self._error(503, "server.auth_key 未配置：请在 data/.config.yaml 中固定它")
        if not self._authorized(request):
            return self._error(401, "X-Notify-Key 无效")
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ValueError):
            return self._error(400, "请求体必须是 JSON")
        if not isinstance(payload, dict):
            return self._error(400, "请求体必须是 JSON 对象")

        task_id = payload.get("id")
        if not isinstance(task_id, str) or not task_id.strip():
            return self._error(400, "id 不能为空")
        ok = payload.get("ok", True)
        if not isinstance(ok, bool):
            return self._error(400, "ok 必须是布尔值")
        text = payload.get("text", "")
        if not isinstance(text, str):
            return self._error(400, "text 必须是字符串")
        text = text.strip()
        if len(text) > 4000:
            return self._error(400, "text 超过 4000 字")
        if ok and not text:
            return self._error(400, "text 不能为空")
        error = payload.get("error", "")
        if not isinstance(error, str):
            return self._error(400, "error 必须是字符串")

        if not voice_task_registry.reply(task_id.strip(), text, ok, error[:300]):
            return self._error(404, "任务不存在或已过期")
        self.logger.bind(tag=TAG).info(
            f"收到语音任务回答 id={task_id.strip()} ok={ok} 字数={len(text)}"
        )
        return web.Response(
            text=json.dumps({"ok": True}, ensure_ascii=False),
            content_type="application/json",
        )
