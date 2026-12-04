import json
import os
import subprocess
import sys
from datetime import datetime
from typing import Dict, List, Optional, Set
from sqlalchemy.orm import Session

from webapp.models.db_models import ExperimentParticipant, ExperimentRun
from deployment.shared.config import FL_SERVER_SCRIPT, FL_SRC_DIR, PROJECT_ROOT
from deployment.shared.protocol import (
    AgentCommandMessage,
    CommandType,
    ExperimentState,
    StartClientPayload,
    VALID_STATE_TRANSITIONS,
)
from deployment.server.ws_bridge import AgentWSBridge, agent_ws_bridge


class InvalidStateTransitionError(ValueError):
    """Raised when an invalid experiment state transition is attempted."""


class ExperimentOrchestrator:
    """Manages experiment lifecycle, state machine, and Flower server subprocess."""

    def __init__(self, ws_bridge: Optional[AgentWSBridge] = None):
        self.ws_bridge = ws_bridge or agent_ws_bridge
        self._server_procs: Dict[str, subprocess.Popen] = {}
        self._agent_logs: Dict[str, Dict[str, List[str]]] = {}  # run_id -> {hospital_code: [lines]}
        self._participants: Dict[str, Set[str]] = {}  # run_id -> {hospital_code}

    def transition_state(
        self,
        db: Session,
        run: ExperimentRun,
        target_state: ExperimentState,
    ) -> ExperimentRun:
        current = ExperimentState(run.status)
        if target_state not in VALID_STATE_TRANSITIONS[current]:
            raise InvalidStateTransitionError(
                f"Cannot transition experiment {run.run_id} from {current.value} to {target_state.value}"
            )
        run.status = target_state.value
        now = datetime.utcnow()
        if target_state == ExperimentState.RUNNING and run.started_at is None:
            run.started_at = now
        if target_state in (
            ExperimentState.COMPLETED,
            ExperimentState.FAILED,
            ExperimentState.INTERRUPTED,
        ):
            run.completed_at = now
        db.commit()
        db.refresh(run)
        return run

    def create_experiment(
        self,
        db: Session,
        run_id: str,
        experiment_name: str,
        training_mode: str = "warm_start",
        num_rounds: int = 10,
        config: Optional[dict] = None,
    ) -> ExperimentRun:
        run = ExperimentRun(
            run_id=run_id,
            experiment_name=experiment_name,
            training_mode=training_mode,
            status=ExperimentState.CREATED.value,
            num_rounds=num_rounds,
            config_json=json.dumps(config or {}),
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        return run

    def start_flower_server(
        self,
        db: Session,
        run: ExperimentRun,
        target_clients: int = 3,
        fl_port: int = 8080,
    ) -> subprocess.Popen:
        self.transition_state(db, run, ExperimentState.VALIDATING)
        self.transition_state(db, run, ExperimentState.STARTING_SERVER)

        env = os.environ.copy()
        pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{PROJECT_ROOT}{os.pathsep}{FL_SRC_DIR}" + (f"{os.pathsep}{pp}" if pp else "")
        env["RUN_ID"] = run.run_id
        env["EXPERIMENT_NAME"] = run.experiment_name or run.run_id
        env["TRAINING_MODE"] = run.training_mode
        env["NUM_ROUNDS"] = str(run.num_rounds)
        env["TARGET_CLIENTS"] = str(target_clients)
        env["FL_PORT"] = str(fl_port)
        env["FL_SERVER_BIND"] = "0.0.0.0"

        try:
            proc = subprocess.Popen(
                [sys.executable, str(FL_SERVER_SCRIPT)],
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if proc.poll() is not None and proc.returncode != 0:
                self.transition_state(db, run, ExperimentState.FAILED)
                raise RuntimeError(f"Flower server exited immediately with code {proc.returncode}")
            self._server_procs[run.run_id] = proc
            self.transition_state(db, run, ExperimentState.WAITING_FOR_CLIENTS)
            return proc
        except Exception:
            if ExperimentState(run.status) != ExperimentState.FAILED:
                self.transition_state(db, run, ExperimentState.FAILED)
            raise

    async def notify_agents_start(
        self,
        db: Session,
        run: ExperimentRun,
        hospital_codes: List[str],
        server_address: str,
        local_epochs: int = 2,
        batch_size: int = 32,
        use_dp: bool = False,
        use_quantization: bool = True,
    ) -> Dict[str, bool]:
        payload = StartClientPayload(
            run_id=run.run_id,
            server_address=server_address,
            num_rounds=run.num_rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            use_dp=use_dp,
            use_quantization=use_quantization,
        )
        cmd = AgentCommandMessage(command=CommandType.START_CLIENT, payload=payload)
        self._participants.setdefault(run.run_id, set()).update(hospital_codes)
        for code in hospital_codes:
            exists = (
                db.query(ExperimentParticipant)
                .filter(
                    ExperimentParticipant.run_id == run.run_id,
                    ExperimentParticipant.hospital_code == code,
                )
                .first()
            )
            if not exists:
                db.add(ExperimentParticipant(run_id=run.run_id, hospital_code=code))
        db.commit()
        delivery: Dict[str, bool] = {}
        for code in hospital_codes:
            delivery[code] = await self.ws_bridge.send_command(code, cmd)
        if any(delivery.values()) and ExperimentState(run.status) == ExperimentState.WAITING_FOR_CLIENTS:
            self.transition_state(db, run, ExperimentState.RUNNING)
        return delivery

    def stop_experiment(self, db: Session, run: ExperimentRun, interrupted: bool = True) -> ExperimentRun:
        current = ExperimentState(run.status)
        if current in (ExperimentState.WAITING_FOR_CLIENTS, ExperimentState.RUNNING):
            self.transition_state(db, run, ExperimentState.STOPPING)

        proc = self._server_procs.pop(run.run_id, None)
        if proc and proc.poll() is None:
            proc.terminate()

        target = ExperimentState.INTERRUPTED if interrupted else ExperimentState.COMPLETED
        return self.transition_state(db, run, target)

    def is_participant(self, run_id: str, hospital_code: str, db: Optional[Session] = None) -> bool:
        parts = self._participants.get(run_id)
        if parts is not None:
            return hospital_code in parts
        if db is not None:
            rows = db.query(ExperimentParticipant).filter(ExperimentParticipant.run_id == run_id).all()
            if rows:
                return any(r.hospital_code == hospital_code for r in rows)
        return True

    def append_agent_logs(self, run_id: str, hospital_code: str, lines: List[str]) -> None:
        if not run_id:
            return
        buf = self._agent_logs.setdefault(run_id, {}).setdefault(hospital_code, [])
        buf.extend(lines)
        if len(buf) > 2000:
            del buf[: len(buf) - 2000]


orchestrator = ExperimentOrchestrator()
