from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from sqlalchemy.orm import Session

from ..core.dependencies import get_authenticated_agent
from ..core.security import hash_agent_token
from ..database.connection import get_db
from ..models.db_models import AgentSession, ClientAgent, ExperimentRun, Hospital
from deployment.server.agent_registry import AgentRegistry
from deployment.server.orchestrator import orchestrator
from deployment.server.ws_bridge import agent_ws_bridge
from deployment.shared.protocol import (
    AgentAckMessage,
    AgentHeartbeatRequest,
    AgentLogBatchRequest,
    AgentRegisterRequest,
    AgentRegisterResponse,
)

router = APIRouter(prefix="/api/agent", tags=["Agent"])
_registry = AgentRegistry()


@router.post("/register", response_model=AgentRegisterResponse)
def register_agent(
    req: AgentRegisterRequest,
    agent: ClientAgent = Depends(get_authenticated_agent),
    db: Session = Depends(get_db),
):
    return _registry.register_agent(db, agent, req)


@router.post("/heartbeat")
def agent_heartbeat(
    req: AgentHeartbeatRequest,
    agent: ClientAgent = Depends(get_authenticated_agent),
    db: Session = Depends(get_db),
):
    ok = _registry.record_heartbeat(db, agent, req)
    if not ok:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Active agent session not found",
        )
    return {"status": "ok"}


@router.post("/logs")
def ingest_agent_logs(
    req: AgentLogBatchRequest,
    agent: ClientAgent = Depends(get_authenticated_agent),
    db: Session = Depends(get_db),
):
    session = (
        db.query(AgentSession)
        .filter(
            AgentSession.agent_id == agent.id,
            AgentSession.session_id == req.session_id,
            AgentSession.status == "active",
        )
        .first()
    )
    if not session:
        raise HTTPException(status_code=403, detail="Invalid or inactive agent session")

    hospital = db.query(Hospital).filter(Hospital.id == agent.hospital_id).first()
    if not hospital:
        raise HTTPException(status_code=404, detail="Hospital not found")

    if req.run_id:
        run = db.query(ExperimentRun).filter(ExperimentRun.run_id == req.run_id).first()
        if not run:
            raise HTTPException(status_code=404, detail="Experiment run not found")
        if not orchestrator.is_participant(req.run_id, hospital.code):
            raise HTTPException(status_code=403, detail="Agent is not a participant in this experiment")
        if req.lines:
            orchestrator.append_agent_logs(req.run_id, hospital.code, req.lines)
    return {"accepted": len(req.lines)}


@router.websocket("/ws/{hospital_code}")
async def agent_websocket(
    websocket: WebSocket,
    hospital_code: str,
    db: Session = Depends(get_db),
):
    token = websocket.headers.get("x-agent-token", "").strip()
    if not token:
        await websocket.close(code=4001, reason="Unauthorized")
        return

    token_hash = hash_agent_token(token)
    agent = db.query(ClientAgent).filter(ClientAgent.agent_token_hash == token_hash).first()
    if not agent or agent.revoked_at is not None or agent.status == "revoked":
        await websocket.close(code=4001, reason="Unauthorized")
        return

    hospital = db.query(Hospital).filter(Hospital.id == agent.hospital_id).first()
    if not hospital or not hospital.is_active or hospital.code != hospital_code:
        await websocket.close(code=4003, reason="Forbidden")
        return

    await agent_ws_bridge.connect(hospital.code, websocket)
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                ack = AgentAckMessage.model_validate_json(raw)
                agent_ws_bridge.record_ack(hospital.code, ack)
            except Exception:
                pass
    except WebSocketDisconnect:
        agent_ws_bridge.disconnect(hospital.code)
        _registry.mark_disconnected(db, agent)
    except Exception:
        agent_ws_bridge.disconnect(hospital.code)
        _registry.mark_disconnected(db, agent)
