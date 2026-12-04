import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deployment.agent.log_streamer import LogStreamer
from deployment.agent.process_runner import LocalClientRunner
from deployment.server.agent_registry import AgentRegistry
from deployment.server.orchestrator import ExperimentOrchestrator, InvalidStateTransitionError
from deployment.shared.protocol import (
    ExperimentState,
    StartClientPayload,
)
from webapp.core.security import create_access_token, generate_agent_token, get_password_hash, hash_agent_token
from webapp.database.connection import Base, get_db
from webapp.main import app
from webapp.models.db_models import ClientAgent, ExperimentRun, Hospital, User, UserRole


class TestDeploymentPhase2(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_phase2.db"
        self.engine = create_engine(
            f"sqlite:///{self.db_path.as_posix()}",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

        def override_get_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

        db = self.SessionLocal()
        self.hosp_a = Hospital(name="Hospital A", code="HOSP_A", is_active=True)
        self.hosp_b = Hospital(name="Hospital B", code="HOSP_B", is_active=True)
        db.add_all([self.hosp_a, self.hosp_b])
        db.commit()
        db.refresh(self.hosp_a)
        db.refresh(self.hosp_b)

        self.token_a = generate_agent_token()
        self.token_revoked = generate_agent_token()

        self.agent_a = ClientAgent(
            hospital_id=self.hosp_a.id,
            agent_name="laptop_a",
            agent_token_hash=hash_agent_token(self.token_a),
            status="offline",
        )
        self.agent_revoked = ClientAgent(
            hospital_id=self.hosp_b.id,
            agent_name="laptop_b_revoked",
            agent_token_hash=hash_agent_token(self.token_revoked),
            status="revoked",
            revoked_at=datetime.utcnow(),
        )
        db.add_all([self.agent_a, self.agent_revoked])
        db.commit()
        self.agent_a_id = self.agent_a.id
        db.close()

    def tearDown(self):
        app.dependency_overrides.clear()
        self.engine.dispose()
        self.temp_dir.cleanup()

    def test_agent_registration_and_heartbeat(self):
        res = self.client.post(
            "/api/agent/register",
            json={"agent_name": "laptop_a", "agent_version": "1.0.0", "dataset_version": "dataset_v001"},
            headers={"X-Agent-Token": self.token_a},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["hospital_code"], "HOSP_A")
        self.assertEqual(data["status"], "idle")

        hb = self.client.post(
            "/api/agent/heartbeat",
            json={"session_id": data["session_id"], "status": "idle", "dataset_version": "dataset_v001"},
            headers={"X-Agent-Token": self.token_a},
        )
        self.assertEqual(hb.status_code, 200)

    def test_invalid_and_revoked_tokens_rejected(self):
        r1 = self.client.post(
            "/api/agent/register",
            json={"agent_name": "x"},
            headers={"X-Agent-Token": "invalid_token"},
        )
        self.assertEqual(r1.status_code, 401)

        r2 = self.client.post(
            "/api/agent/register",
            json={"agent_name": "y"},
            headers={"X-Agent-Token": self.token_revoked},
        )
        self.assertEqual(r2.status_code, 401)

    def test_agent_ws_auth_and_hospital_isolation(self):
        # Hospital A token cannot connect to Hospital B's agent WS
        with self.assertRaises(Exception):
            with self.client.websocket_connect(
                "/api/agent/ws/HOSP_B",
                headers={"X-Agent-Token": self.token_a},
            ):
                pass

        # Hospital A token connects to HOSP_A WS
        with self.client.websocket_connect(
            "/api/agent/ws/HOSP_A",
            headers={"X-Agent-Token": self.token_a},
        ) as ws:
            ws.send_json({"command": "ping", "accepted": True, "state": "pong"})

    def test_offline_detection(self):
        db = self.SessionLocal()
        agent = db.query(ClientAgent).filter(ClientAgent.id == self.agent_a_id).first()
        agent.status = "idle"
        agent.last_heartbeat = datetime.utcnow() - timedelta(seconds=120)
        db.commit()

        registry = AgentRegistry(heartbeat_timeout_sec=30)
        marked = registry.detect_offline_agents(db)
        self.assertIn(self.agent_a_id, marked)
        db.refresh(agent)
        self.assertEqual(agent.status, "offline")
        db.close()

    def test_command_payload_validation(self):
        with self.assertRaises(ValueError):
            StartClientPayload(run_id="bad;rm -rf /", server_address="100.64.0.1:8080")
        with self.assertRaises(ValueError):
            StartClientPayload(run_id="run_001", server_address="not_a_host_port")
        valid = StartClientPayload(run_id="run_001", server_address="100.64.0.1:8080")
        self.assertEqual(valid.run_id, "run_001")

    def test_experiment_state_machine_and_interruption(self):
        db = self.SessionLocal()
        orch = ExperimentOrchestrator()
        run = orch.create_experiment(db, run_id="run_test_01", experiment_name="exp1")
        self.assertEqual(run.status, ExperimentState.CREATED.value)

        # Invalid direct jump CREATED -> RUNNING must fail
        with self.assertRaises(InvalidStateTransitionError):
            orch.transition_state(db, run, ExperimentState.RUNNING)

        orch.transition_state(db, run, ExperimentState.VALIDATING)
        orch.transition_state(db, run, ExperimentState.STARTING_SERVER)
        orch.transition_state(db, run, ExperimentState.WAITING_FOR_CLIENTS)
        orch.transition_state(db, run, ExperimentState.RUNNING)

        # Stop -> INTERRUPTED (terminal, no auto-restart)
        orch.stop_experiment(db, run, interrupted=True)
        self.assertEqual(run.status, ExperimentState.INTERRUPTED.value)
        with self.assertRaises(InvalidStateTransitionError):
            orch.transition_state(db, run, ExperimentState.RUNNING)
        db.close()

    @patch("deployment.server.orchestrator.subprocess.Popen")
    def test_flower_server_startup_and_failure(self, mock_popen):
        db = self.SessionLocal()
        orch = ExperimentOrchestrator()
        run = orch.create_experiment(db, run_id="run_srv_fail", experiment_name="exp_fail")

        bad_proc = MagicMock()
        bad_proc.poll.return_value = 1
        bad_proc.returncode = 1
        mock_popen.return_value = bad_proc

        with self.assertRaises(RuntimeError):
            orch.start_flower_server(db, run)
        self.assertEqual(run.status, ExperimentState.FAILED.value)
        db.close()

    @patch("deployment.agent.process_runner.subprocess.Popen")
    def test_local_client_runner_start_and_stop(self, mock_popen):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_proc.stdout = None
        mock_popen.return_value = mock_proc

        runner = LocalClientRunner("Hospital_A", "data/hospital_A")
        payload = StartClientPayload(run_id="run_001", server_address="100.64.0.1:8080")
        runner.start(payload)
        self.assertTrue(runner.is_running())

        runner.stop()
        mock_proc.terminate.assert_called_once()

    def test_log_batching_and_delivery(self):
        db = self.SessionLocal()
        db.add(ExperimentRun(run_id="run_logs_1", experiment_name="exp_logs", status=ExperimentState.RUNNING.value))
        db.commit()
        db.close()

        reg = self.client.post(
            "/api/agent/register",
            json={"agent_name": "laptop_a"},
            headers={"X-Agent-Token": self.token_a},
        ).json()

        res = self.client.post(
            "/api/agent/logs",
            json={"session_id": reg["session_id"], "run_id": "run_logs_1", "lines": ["line 1", "line 2"]},
            headers={"X-Agent-Token": self.token_a},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["accepted"], 2)

        # Reject invalid session_id
        bad_sess = self.client.post(
            "/api/agent/logs",
            json={"session_id": "non_existent_session", "run_id": "run_logs_1", "lines": ["x"]},
            headers={"X-Agent-Token": self.token_a},
        )
        self.assertEqual(bad_sess.status_code, 403)

        # Reject non-existent run_id
        bad_run = self.client.post(
            "/api/agent/logs",
            json={"session_id": reg["session_id"], "run_id": "no_such_run", "lines": ["x"]},
            headers={"X-Agent-Token": self.token_a},
        )
        self.assertEqual(bad_run.status_code, 404)

        streamer = LogStreamer("http://localhost:8000", self.token_a, reg["session_id"], batch_size=2)
        with patch.object(streamer, "_post_batch", return_value=True) as mock_post:
            streamer.append("a")
            mock_post.assert_not_called()
            streamer.append("b")
            mock_post.assert_called_once_with(["a", "b"])

    def test_unauthorized_experiment_log_submission(self):
        from deployment.server.orchestrator import orchestrator
        db = self.SessionLocal()
        db.add(ExperimentRun(run_id="run_b_only", experiment_name="exp_b", status=ExperimentState.RUNNING.value))
        db.commit()
        db.close()

        orchestrator._participants["run_b_only"] = {"HOSP_B"}
        reg = self.client.post(
            "/api/agent/register",
            json={"agent_name": "laptop_a"},
            headers={"X-Agent-Token": self.token_a},
        ).json()

        res = self.client.post(
            "/api/agent/logs",
            json={"session_id": reg["session_id"], "run_id": "run_b_only", "lines": ["intrusion"]},
            headers={"X-Agent-Token": self.token_a},
        )
        self.assertEqual(res.status_code, 403)

    @patch("deployment.server.orchestrator.subprocess.Popen")
    def test_admin_api_provisioning_and_experiment_orchestration(self, mock_popen):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None
        mock_popen.return_value = mock_proc

        db = self.SessionLocal()
        hosp_a_id = db.query(Hospital).filter(Hospital.code == "HOSP_A").first().id
        admin = User(
            username="p22_admin",
            email="p22_admin@test.local",
            hashed_password=get_password_hash("AdminPass!123"),
            full_name="P22 Admin",
            role=UserRole.ADMIN,
            is_active=True,
        )
        hosp_user = User(
            username="p22_hosp",
            email="p22_hosp@test.local",
            hashed_password=get_password_hash("HospPass!123"),
            full_name="P22 Hosp",
            role=UserRole.HOSPITAL,
            hospital_id=hosp_a_id,
            is_active=True,
        )
        db.add_all([admin, hosp_user])
        db.commit()
        db.close()

        admin_tok = create_access_token({"sub": "p22_admin", "role": "admin", "hospital_id": None})
        hosp_tok = create_access_token({"sub": "p22_hosp", "role": "hospital", "hospital_id": hosp_a_id})

        # Hospital user rejected from provisioning
        r_forbid = self.client.post(
            f"/api/admin/agents/provision?hospital_id={hosp_a_id}&agent_name=unauth",
            headers={"Authorization": f"Bearer {hosp_tok}"},
        )
        self.assertEqual(r_forbid.status_code, 403)

        # Admin provisions agent -> plaintext returned once
        r_prov = self.client.post(
            f"/api/admin/agents/provision?hospital_id={hosp_a_id}&agent_name=laptop_new",
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        self.assertEqual(r_prov.status_code, 200)
        prov_data = r_prov.json()
        self.assertTrue(prov_data["plaintext_token"].startswith("fl_agent_"))

        # Listing agents never exposes token
        r_list = self.client.get("/api/admin/agents", headers={"Authorization": f"Bearer {admin_tok}"})
        self.assertEqual(r_list.status_code, 200)
        for item in r_list.json():
            self.assertNotIn("plaintext_token", item)
            self.assertNotIn("agent_token_hash", item)

        # Revoke provisioned agent
        r_rev = self.client.post(
            f"/api/admin/agents/{prov_data['agent_id']}/revoke",
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        self.assertEqual(r_rev.status_code, 200)
        self.assertEqual(r_rev.json()["status"], "revoked")

        # Start experiment via Admin API
        r_start = self.client.post(
            "/api/admin/experiments/orchestrate/start?run_id=run_p22_1&experiment_name=exp_p22&server_address=100.64.0.1:8080",
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        self.assertEqual(r_start.status_code, 200)
        self.assertEqual(r_start.json()["run_id"], "run_p22_1")

        # Overlapping experiment rejected with 409
        r_overlap = self.client.post(
            "/api/admin/experiments/orchestrate/start?run_id=run_p22_2&experiment_name=exp_p22_2&server_address=100.64.0.1:8080",
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        self.assertEqual(r_overlap.status_code, 409)

        # Stop active experiment
        r_stop = self.client.post(
            "/api/admin/experiments/orchestrate/stop?run_id=run_p22_1",
            headers={"Authorization": f"Bearer {admin_tok}"},
        )
        self.assertEqual(r_stop.status_code, 200)
        self.assertEqual(r_stop.json()["status"], "INTERRUPTED")


if __name__ == "__main__":
    unittest.main()
