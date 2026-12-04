import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FL_SRC_DIR = PROJECT_ROOT / "federated_healthcare" / "src"
FL_SERVER_SCRIPT = FL_SRC_DIR / "server.py"
FL_CLIENT_SCRIPT = FL_SRC_DIR / "client.py"


@dataclass
class AgentConfig:
    backend_url: str
    agent_token: str
    client_name: str
    data_path: str
    agent_name: str
    agent_version: str = "1.0.0"
    heartbeat_interval_sec: float = 10.0
    reconnect_delay_sec: float = 5.0

    @classmethod
    def from_env(cls) -> "AgentConfig":
        backend_url = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
        agent_token = os.getenv("AGENT_TOKEN", "").strip()
        client_name = os.getenv("CLIENT_NAME", "Hospital_A").strip()
        data_path = os.getenv("DATA_PATH", "").strip()
        agent_name = os.getenv("AGENT_NAME", f"{client_name}_laptop").strip()
        if not agent_token:
            raise RuntimeError("AGENT_TOKEN environment variable is required to start the client agent.")
        return cls(
            backend_url=backend_url,
            agent_token=agent_token,
            client_name=client_name,
            data_path=data_path,
            agent_name=agent_name,
            heartbeat_interval_sec=float(os.getenv("HEARTBEAT_INTERVAL_SEC", "10.0")),
            reconnect_delay_sec=float(os.getenv("RECONNECT_DELAY_SEC", "5.0")),
        )
