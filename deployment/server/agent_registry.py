import uuid
from datetime import datetime, timedelta
from typing import List, Optional
from sqlalchemy.orm import Session

from webapp.models.db_models import ClientAgent, AgentSession, Hospital
from deployment.shared.protocol import (
    AgentHeartbeatRequest,
    AgentRegisterRequest,
    AgentRegisterResponse,
    AgentStatus,
)


class AgentRegistry:
    """Manages hospital client agent registration, sessions, and liveness."""

    def __init__(self, heartbeat_timeout_sec: int = 30):
        self.heartbeat_timeout_sec = heartbeat_timeout_sec

    def register_agent(
        self,
        db: Session,
        agent: ClientAgent,
        req: AgentRegisterRequest,
    ) -> AgentRegisterResponse:
        now = datetime.utcnow()
        hospital = db.query(Hospital).filter(Hospital.id == agent.hospital_id).first()
        if not hospital:
            raise ValueError(f"Hospital {agent.hospital_id} not found")

        agent.agent_name = req.agent_name
        agent.agent_version = req.agent_version
        if req.tailscale_ip:
            agent.tailscale_ip = req.tailscale_ip
        if req.dataset_version:
            agent.dataset_version = req.dataset_version
        agent.status = AgentStatus.IDLE.value
        agent.last_heartbeat = now

        # Close any previous active sessions for this agent
        prev_sessions = (
            db.query(AgentSession)
            .filter(AgentSession.agent_id == agent.id, AgentSession.status == "active")
            .all()
        )
        for sess in prev_sessions:
            sess.status = "disconnected"
            sess.disconnected_at = now

        session_id = uuid.uuid4().hex
        new_session = AgentSession(
            agent_id=agent.id,
            session_id=session_id,
            connected_at=now,
            last_heartbeat=now,
            status="active",
        )
        db.add(new_session)
        hospital.last_seen = now
        db.commit()

        return AgentRegisterResponse(
            agent_id=agent.id,
            hospital_id=hospital.id,
            hospital_code=hospital.code,
            session_id=session_id,
            status=agent.status,
        )

    def record_heartbeat(
        self,
        db: Session,
        agent: ClientAgent,
        req: AgentHeartbeatRequest,
    ) -> bool:
        now = datetime.utcnow()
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
            return False

        agent.status = req.status.value
        agent.last_heartbeat = now
        if req.dataset_version:
            agent.dataset_version = req.dataset_version
        if req.tailscale_ip:
            agent.tailscale_ip = req.tailscale_ip

        session.last_heartbeat = now

        hospital = db.query(Hospital).filter(Hospital.id == agent.hospital_id).first()
        if hospital:
            hospital.last_seen = now

        db.commit()
        return True

    def mark_disconnected(self, db: Session, agent: ClientAgent) -> None:
        now = datetime.utcnow()
        agent.status = AgentStatus.OFFLINE.value
        active_sessions = (
            db.query(AgentSession)
            .filter(AgentSession.agent_id == agent.id, AgentSession.status == "active")
            .all()
        )
        for sess in active_sessions:
            sess.status = "disconnected"
            sess.disconnected_at = now
        db.commit()

    def detect_offline_agents(self, db: Session) -> List[int]:
        """Mark agents as offline if their last heartbeat exceeded timeout."""
        cutoff = datetime.utcnow() - timedelta(seconds=self.heartbeat_timeout_sec)
        stale_agents = (
            db.query(ClientAgent)
            .filter(
                ClientAgent.status.in_([AgentStatus.IDLE.value, AgentStatus.TRAINING.value]),
                ClientAgent.last_heartbeat < cutoff,
            )
            .all()
        )
        marked_ids: List[int] = []
        for agent in stale_agents:
            self.mark_disconnected(db, agent)
            marked_ids.append(agent.id)
        return marked_ids
