import json
import threading
import urllib.request
from typing import List, Optional

from deployment.agent.auth import build_auth_headers
from deployment.shared.protocol import AgentLogBatchRequest


class LogStreamer:
    """Buffers stdout/stderr lines from client.py and ships them in batches."""

    def __init__(
        self,
        backend_url: str,
        agent_token: str,
        session_id: str,
        batch_size: int = 20,
    ):
        self.backend_url = backend_url.rstrip("/")
        self.agent_token = agent_token
        self.session_id = session_id
        self.batch_size = batch_size
        self._buffer: List[str] = []
        self._lock = threading.Lock()
        self.current_run_id: Optional[str] = None

    def append(self, line: str) -> None:
        flush_batch: Optional[List[str]] = None
        with self._lock:
            self._buffer.append(line.rstrip("\r\n"))
            if len(self._buffer) >= self.batch_size:
                flush_batch = self._buffer[:]
                self._buffer.clear()
        if flush_batch:
            self._post_batch(flush_batch)

    def flush(self) -> None:
        with self._lock:
            if not self._buffer:
                return
            batch = self._buffer[:]
            self._buffer.clear()
        self._post_batch(batch)

    def _post_batch(self, lines: List[str]) -> bool:
        payload = AgentLogBatchRequest(
            session_id=self.session_id,
            run_id=self.current_run_id,
            lines=lines,
        ).model_dump()
        req = urllib.request.Request(
            f"{self.backend_url}/api/agent/logs",
            data=json.dumps(payload).encode("utf-8"),
            headers=build_auth_headers(self.agent_token),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False
