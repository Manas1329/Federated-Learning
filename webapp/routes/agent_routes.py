from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ..core.dependencies import get_authenticated_agent
from ..core.security import hash_agent_token
from ..database.connection import get_db
from ..models.db_models import (
    AgentSession,
    ApprovedModelPackage,
    ClientAgent,
    ExperimentRun,
    Hospital,
    HospitalModelSync,
)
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
        if not orchestrator.is_participant(req.run_id, hospital.code, db=db):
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


@router.get("/models/approved")
def list_approved_models_for_agent(
    agent: ClientAgent = Depends(get_authenticated_agent),
    db: Session = Depends(get_db),
):
    pkgs = (
        db.query(ApprovedModelPackage)
        .filter(ApprovedModelPackage.approval_status == "approved")
        .order_by(ApprovedModelPackage.approved_at.desc())
        .all()
    )
    return [
        {
            "model_version": p.model_version,
            "run_id": p.run_id,
            "checksum_sha256": p.checksum_sha256,
            "architecture": p.architecture,
            "input_shape": p.input_shape,
            "preprocessing_json": p.preprocessing_json,
            "class_mapping_json": p.class_mapping_json,
            "approved_at": p.approved_at.isoformat() + "Z",
        }
        for p in pkgs
    ]


@router.get("/models/approved/{model_version}/download")
def download_approved_model(
    model_version: str,
    agent: ClientAgent = Depends(get_authenticated_agent),
    db: Session = Depends(get_db),
):
    pkg = (
        db.query(ApprovedModelPackage)
        .filter(
            ApprovedModelPackage.model_version == model_version,
            ApprovedModelPackage.approval_status == "approved",
        )
        .first()
    )
    if not pkg:
        raise HTTPException(status_code=404, detail="Approved model package not found")
    fpath = Path(pkg.file_path)
    if not fpath.is_file():
        raise HTTPException(status_code=404, detail="Model weights file missing on server")
    return FileResponse(
        path=str(fpath),
        filename=f"{model_version}.pth",
        media_type="application/octet-stream",
        headers={"X-Model-Checksum": pkg.checksum_sha256},
    )


@router.post("/models/sync-status")
def report_model_sync_status(
    payload: dict,
    agent: ClientAgent = Depends(get_authenticated_agent),
    db: Session = Depends(get_db),
):
    model_version = str(payload.get("model_version", "")).strip()
    if not model_version:
        raise HTTPException(status_code=400, detail="model_version is required")
    sync = (
        db.query(HospitalModelSync)
        .filter(
            HospitalModelSync.hospital_id == agent.hospital_id,
            HospitalModelSync.model_version == model_version,
        )
        .first()
    )
    if not sync:
        sync = HospitalModelSync(
            hospital_id=agent.hospital_id,
            model_version=model_version,
        )
        db.add(sync)
    sync.status = str(payload.get("status", "installed"))
    sync.checksum_verified = bool(payload.get("checksum_verified", False))
    sync.error_message = payload.get("error_message")
    db.commit()
    return {"success": True, "model_version": model_version, "status": sync.status}
