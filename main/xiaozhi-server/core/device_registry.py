"""device_id -> live connection, so the HTTP side can push to a board it does not own.

The websocket server creates one ConnectionHandler per connection and keeps no table
(index-based lookup existed only in forks), which is why a push API had nothing to push
to. Registration happens in ConnectionHandler.handle_connection once the device id is
known; close() removes it again. Unregistering only drops the entry if it still points at
the same handler, so a fast reconnect cannot be evicted by the old connection's cleanup.
"""

from typing import TYPE_CHECKING, Dict, List, Optional

if TYPE_CHECKING:
    from core.connection import ConnectionHandler


class DeviceRegistry:
    def __init__(self) -> None:
        self._connections: Dict[str, "ConnectionHandler"] = {}

    def register(self, device_id: Optional[str], handler: "ConnectionHandler") -> None:
        if not device_id:
            return
        previous = self._connections.get(device_id)
        if previous is not None and previous is not handler:
            # Same board reconnecting before the old socket finished dying: the newest
            # handler wins, because that is the socket the device actually listens on.
            pass
        self._connections[device_id] = handler

    def unregister(self, device_id: Optional[str], handler: "ConnectionHandler") -> None:
        if not device_id:
            return
        if self._connections.get(device_id) is handler:
            self._connections.pop(device_id, None)

    def get(self, device_id: str) -> "ConnectionHandler | None":
        return self._connections.get(device_id)

    def ids(self) -> List[str]:
        return list(self._connections.keys())

    def snapshot(self) -> List[dict]:
        result = []
        for device_id, handler in self._connections.items():
            result.append(
                {
                    "device_id": device_id,
                    "client_ip": getattr(handler, "client_ip", None),
                    "speaking": bool(getattr(handler, "client_is_speaking", False)),
                    "session_id": getattr(handler, "session_id", None),
                }
            )
        return result


registry = DeviceRegistry()
