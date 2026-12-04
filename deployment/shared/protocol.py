import re
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional, Set
from pydantic import BaseModel, Field, field_validator


class AgentStatus(str, Enum):
    OFFLINE = "offline"
    IDLE = "idle"
    TRAINING = "training"
    ERROR = "error"
    REVOKED = "revoked"


class ExperimentState(str, Enum):
    CREATED = "CREATED"
    VALIDATING = "VALIDATING"
    STARTING_SERVER = "STARTING_SERVER"
    WAITING_FOR_CLIENTS = "WAITING_FOR_CLIENTS"
    RUNNING = "RUNNING"
    STOPPING = "STOPPING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    INTERRUPTED = "INTERRUPTED"


VALID_STATE_TRANSITIONS: Dict[ExperimentState, Set[ExperimentState]] = {
    ExperimentState.CREATED: {ExperimentState.VALIDATING, ExperimentState.FAILED},
    ExperimentState.VALIDATING: {ExperimentState.STARTING_SERVER, ExperimentState.FAILED},
    ExperimentState.STARTING_SERVER: {
        ExperimentState.WAITING_FOR_CLIENTS,
        ExperimentState.FAILED,
        ExperimentState.INTERRUPTED,
    },
    ExperimentState.WAITING_FOR_CLIENTS: {
        ExperimentState.RUNNING,
        ExperimentState.STOPPING,
        ExperimentState.FAILED,
        ExperimentState.INTERRUPTED,
    },
    ExperimentState.RUNNING: {
        ExperimentState.STOPPING,
        ExperimentState.COMPLETED,
        ExperimentState.FAILED,
        ExperimentState.INTERRUPTED,
    },
    ExperimentState.STOPPING: {
        ExperimentState.COMPLETED,
        ExperimentState.INTERRUPTED,
        ExperimentState.FAILED,
    },
    ExperimentState.COMPLETED: set(),
    ExperimentState.FAILED: set(),
    ExperimentState.INTERRUPTED: set(),
}


class CommandType(str, Enum):
    START_CLIENT = "start_client"
    STOP_CLIENT = "stop_client"
    PING = "ping"


_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_SAFE_ADDR_RE = re.compile(r"^[A-Za-z0-9_.-]+:[0-9]{1,5}$")


class AgentRegisterRequest(BaseModel):
    agent_name: str = Field(..., min_length=1, max_length=100)
    agent_version: str = Field(default="1.0.0", max_length=50)
    tailscale_ip: Optional[str] = Field(default=None, max_length=64)
    dataset_version: Optional[str] = Field(default=None, max_length=64)


class AgentRegisterResponse(BaseModel):
    agent_id: int
    hospital_id: int
    hospital_code: str
    session_id: str
    status: str


class AgentHeartbeatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    status: AgentStatus = AgentStatus.IDLE
    dataset_version: Optional[str] = Field(default=None, max_length=64)
    tailscale_ip: Optional[str] = Field(default=None, max_length=64)


class AgentLogBatchRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    run_id: Optional[str] = Field(default=None, max_length=64)
    lines: List[str] = Field(default_factory=list, max_length=500)


class StartClientPayload(BaseModel):
    run_id: str
    server_address: str
    num_rounds: int = Field(default=10, ge=1, le=200)
    local_epochs: int = Field(default=2, ge=1, le=50)
    batch_size: int = Field(default=32, ge=1, le=256)
    use_dp: bool = False
    use_quantization: bool = True

    @field_validator("run_id")
    @classmethod
    def validate_run_id(cls, v: str) -> str:
        if not _SAFE_ID_RE.match(v):
            raise ValueError(f"Invalid run_id format: {v!r}")
        return v

    @field_validator("server_address")
    @classmethod
    def validate_server_address(cls, v: str) -> str:
        if not _SAFE_ADDR_RE.match(v):
            raise ValueError(f"Invalid server_address format: {v!r}")
        return v


class AgentCommandMessage(BaseModel):
    command: CommandType
    payload: Optional[StartClientPayload] = None
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


class AgentAckMessage(BaseModel):
    command: CommandType
    run_id: Optional[str] = None
    accepted: bool = True
    state: str = "acknowledged"
    error: Optional[str] = None
