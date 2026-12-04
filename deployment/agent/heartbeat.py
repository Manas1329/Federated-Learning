import threading
import time
from typing import Callable, Optional
import urllib.request
import json

from deployment.agent.auth import build_auth_headers
from deployment.shared.protocol import AgentHeartbeatRequest, AgentStatus


class HeartbeatReporter:
    """Periodically sends agent status and local dataset_version to the central backend."""

    def __init__(
        self,
        backend_url: str,
        agent_token: str,
        session_id: str,
        interval_sec: float = 10.0,
        status_fn: Optional[Callable[[], AgentStatus]] = None,
        dataset_version: Optional[str] = None,
    ):
        self.backend_url = backend_url.rstrip("/")
        self.agent_token = agent_token
        self.session_id = session_id
        self.interval_sec = interval_sec
        self.status_fn = status_fn or (lambda: AgentStatus.IDLE)
        self.dataset_version = dataset_version
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def send_once(self) -> bool:
        payload = AgentHeartbeatRequest(
            session_id=self.session_id,
            status=self.status_fn(),
            dataset_version=self.dataset_version,
        ).model_dump()
        req = urllib.request.Request(
            f"{self.backend_url}/api/agent/heartbeat",
            data=json.dumps(payload).encode("utf-8"),
            headers=build_auth_headers(self.agent_token),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self.send_once()
            self._stop_event.wait(self.interval_sec)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2)
