import hashlib
import hmac
import secrets
import threading
from datetime import datetime, timedelta
from typing import Optional, Dict, Any

import bcrypt
from jose import JWTError, jwt

from ..core.config import settings


# In-memory single-use WebSocket ticket store: ticket_id -> {sub, role, hospital_id, exp}
_WS_TICKETS: Dict[str, Dict[str, Any]] = {}
_WS_TICKETS_LOCK = threading.Lock()


def verify_password(plain_password: str, hashed_password: str) -> bool:
    if not plain_password or not hashed_password:
        return False
    pw_bytes = plain_password.encode("utf-8")[:72]
    hash_bytes = hashed_password.encode("utf-8") if isinstance(hashed_password, str) else hashed_password
    return bcrypt.checkpw(pw_bytes, hash_bytes)


def get_password_hash(password: str) -> str:
    pw_bytes = password.encode("utf-8")[:72]
    return bcrypt.hashpw(pw_bytes, bcrypt.gensalt()).decode("utf-8")


def create_access_token(
    subject: Dict[str, Any],
    expires_delta: Optional[timedelta] = None
) -> str:
    to_encode = subject.copy()
    now = datetime.utcnow()
    if expires_delta:
        expire = now + expires_delta
    else:
        expire = now + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    to_encode.update({"exp": expire, "iat": now})
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def decode_access_token(token: str) -> Optional[Dict[str, Any]]:
    try:
        payload = jwt.decode(
            token,
            settings.SECRET_KEY,
            algorithms=[settings.ALGORITHM],
            options={"require": ["exp", "sub"]},
        )
        if not isinstance(payload.get("sub"), str) or not payload.get("role"):
            return None
        return payload
    except JWTError:
        return None


# ------------------------------------------------------------------
# Short-lived, single-use WebSocket connection tickets
# ------------------------------------------------------------------

def create_ws_ticket(username: str, role: str, hospital_id: Optional[int]) -> str:
    """Issue a short-lived, single-use ticket for WebSocket authentication."""
    ticket = secrets.token_urlsafe(32)
    expires_at = datetime.utcnow() + timedelta(seconds=settings.WS_TICKET_EXPIRE_SECONDS)
    with _WS_TICKETS_LOCK:
        # Prune expired tickets opportunistically
        now = datetime.utcnow()
        expired = [k for k, v in _WS_TICKETS.items() if v["exp"] <= now]
        for k in expired:
            _WS_TICKETS.pop(k, None)
        _WS_TICKETS[ticket] = {
            "sub": username,
            "role": role,
            "hospital_id": hospital_id,
            "exp": expires_at,
        }
    return ticket


def consume_ws_ticket(ticket: str) -> Optional[Dict[str, Any]]:
    """Validate and atomically consume a single-use WebSocket ticket."""
    if not ticket:
        return None
    with _WS_TICKETS_LOCK:
        entry = _WS_TICKETS.pop(ticket, None)
    if not entry:
        return None
    if entry["exp"] <= datetime.utcnow():
        return None
    return entry


# ------------------------------------------------------------------
# Client-Agent Credential Hashing & Verification
# ------------------------------------------------------------------

def generate_agent_token() -> str:
    """Generate a high-entropy plaintext agent token (returned once at provisioning)."""
    return f"fl_agent_{secrets.token_urlsafe(36)}"


def hash_agent_token(plaintext_token: str) -> str:
    """Compute SHA-256 hex digest of an agent token for database storage."""
    return hashlib.sha256(plaintext_token.encode("utf-8")).hexdigest()


def verify_agent_token(plaintext_token: str, stored_hash: str) -> bool:
    """Constant-time verification of a plaintext agent token against its stored hash."""
    if not plaintext_token or not stored_hash:
        return False
    candidate_hash = hash_agent_token(plaintext_token)
    return hmac.compare_digest(candidate_hash, stored_hash)
