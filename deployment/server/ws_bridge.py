from typing import Dict, Optional
from fastapi import WebSocket

from deployment.shared.protocol import AgentAckMessage, AgentCommandMessage


class AgentWSBridge:
    """Manages authenticated WebSocket connections to hospital client agents."""

    def __init__(self):
        self.connections: Dict[str, WebSocket] = {}
        self.acks: Dict[str, Dict[str, AgentAckMessage]] = {}  # run_id -> {hospital_code: ack}

    async def connect(self, hospital_code: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self.connections[hospital_code] = websocket

    def disconnect(self, hospital_code: str) -> None:
        self.connections.pop(hospital_code, None)

    def is_connected(self, hospital_code: str) -> bool:
        return hospital_code in self.connections

    async def send_command(self, hospital_code: str, message: AgentCommandMessage) -> bool:
        ws = self.connections.get(hospital_code)
        if not ws:
            return False
        try:
            await ws.send_json(message.model_dump())
            return True
        except Exception:
            self.disconnect(hospital_code)
            return False

    def record_ack(self, hospital_code: str, ack: AgentAckMessage) -> None:
        if ack.run_id:
            self.acks.setdefault(ack.run_id, {})[hospital_code] = ack

    def get_ack(self, run_id: str, hospital_code: str) -> Optional[AgentAckMessage]:
        return self.acks.get(run_id, {}).get(hospital_code)


agent_ws_bridge = AgentWSBridge()
