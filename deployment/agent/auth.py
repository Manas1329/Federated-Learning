from typing import Dict
from urllib.parse import urlparse


def validate_backend_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid BACKEND_URL: {url!r}")
    return url.rstrip("/")


def build_auth_headers(agent_token: str) -> Dict[str, str]:
    if not agent_token:
        raise ValueError("Agent token must not be empty")
    return {
        "X-Agent-Token": agent_token,
        "Content-Type": "application/json",
    }


def build_ws_url(backend_url: str, hospital_code: str) -> str:
    base = validate_backend_url(backend_url)
    ws_base = base.replace("https://", "wss://", 1).replace("http://", "ws://", 1)
    return f"{ws_base}/api/agent/ws/{hospital_code}"
