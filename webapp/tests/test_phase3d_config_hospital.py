import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from webapp.core.config_manager import decrypt_secret, encrypt_secret
from webapp.core.security import create_access_token, generate_agent_token, get_password_hash, hash_agent_token
from webapp.database.connection import Base, get_db
from webapp.main import app
from webapp.models.db_models import (
    AgentSession,
    AuditEventType,
    AuditLog,
    ClientAgent,
    ExperimentParticipant,
    ExperimentRun,
    Hospital,
    HospitalModelSync,
    ModelUpdate,
    SystemConfigAudit,
    SystemConfigEntry,
    TrainingRound,
    UnlearningRequest,
    User,
    UserRole,
)


class TestPhase3DConfigAndHospital(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_phase3d.db"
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
        db.add(self.hosp_a)
        db.commit()
        db.refresh(self.hosp_a)
        self.hosp_a_id = self.hosp_a.id

        admin = User(
            username="p3d_admin",
            email="p3d_admin@test.local",
            hashed_password=get_password_hash("AdminPass!123"),
            full_name="P3D Admin",
            role=UserRole.ADMIN,
            is_active=True,
        )
        hosp_user = User(
            username="p3d_hosp",
            email="p3d_hosp@test.local",
            hashed_password=get_password_hash("HospPass!123"),
            full_name="P3D Hosp",
            role=UserRole.HOSPITAL,
            hospital_id=self.hosp_a_id,
            is_active=True,
        )
        db.add_all([admin, hosp_user])
        db.commit()
        db.close()

        self.admin_tok = create_access_token({"sub": "p3d_admin", "role": "admin", "hospital_id": None})
        self.hosp_tok = create_access_token({"sub": "p3d_hosp", "role": "hospital", "hospital_id": self.hosp_a_id})

    def tearDown(self):
        app.dependency_overrides.clear()
        self.engine.dispose()
        self.temp_dir.cleanup()

    def test_encryption_at_rest_and_secret_masking(self):
        ct = encrypt_secret("super_secret_webhook_123")
        self.assertNotIn("super_secret_webhook_123", ct)
        self.assertEqual(decrypt_secret(ct), "super_secret_webhook_123")

        # Update secret via API
        res = self.client.put(
            "/api/admin/system-config",
            json={"updates": {"CONFIG_API_WEBHOOK_SECRET": "my_secret_value_99"}},
            headers={"Authorization": f"Bearer {self.admin_tok}"},
        )
        self.assertEqual(res.status_code, 200)

        # GET must never return plaintext secret
        g = self.client.get("/api/admin/system-config", headers={"Authorization": f"Bearer {self.admin_tok}"})
        self.assertEqual(g.status_code, 200)
        secret_item = next(i for i in g.json()["items"] if i["key"] == "CONFIG_API_WEBHOOK_SECRET")
        self.assertTrue(secret_item["is_configured"])
        self.assertNotEqual(secret_item["value"], "my_secret_value_99")

    def test_config_admin_only_unknown_and_invalid_rejected(self):
        # Hospital user denied
        r_forbid = self.client.get("/api/admin/system-config", headers={"Authorization": f"Bearer {self.hosp_tok}"})
        self.assertEqual(r_forbid.status_code, 403)

        # Unknown key rejected
        r_unk = self.client.put(
            "/api/admin/system-config",
            json={"updates": {"ARBITRARY_SHELL_CMD": "rm -rf /"}},
            headers={"Authorization": f"Bearer {self.admin_tok}"},
        )
        self.assertEqual(r_unk.status_code, 400)

        # Invalid value rejected
        r_bad = self.client.put(
            "/api/admin/system-config",
            json={"updates": {"NUM_ROUNDS": 9999}},
            headers={"Authorization": f"Bearer {self.admin_tok}"},
        )
        self.assertEqual(r_bad.status_code, 400)

    def test_training_settings_include_requested_configuration_and_validate_ratios(self):
        headers = {"Authorization": f"Bearer {self.admin_tok}"}
        response = self.client.get("/api/admin/settings", headers=headers)
        self.assertEqual(response.status_code, 200)
        settings = response.json()["settings"]
        expected = {
            "TRAINING_MODE": "warm_start",
            "INIT_MODEL_PATH": "",
            "RUN_ID": "FL-A-20261202-04",
            "EXPERIMENT_SEED": 20261202,
            "SPLIT_SEED": 42,
            "TRAIN_RATIO": 0.70,
            "VALIDATION_RATIO": 0.15,
            "TEST_RATIO": 0.15,
            "NUM_ROUNDS": 10,
            "MIN_ROUNDS": 5,
            "LOCAL_EPOCHS": 2,
            "BATCH_SIZE": 4,
            "LEARNING_RATE": 0.001,
            "TARGET_CLIENTS": 3,
            "MIN_CLIENTS": 2,
            "FORCE_CPU": False,
            "EARLY_STOPPING_ENABLED": True,
            "EARLY_STOPPING_PATIENCE": 5,
            "EARLY_STOPPING_MIN_DELTA": 0.001,
            "USE_QUANTIZATION": True,
            "USE_DP": True,
            "DP_NOISE_MULTIPLIER": 1.0,
            "DP_MAX_GRAD_NORM": 1.0,
            "DP_DELTA": 1e-5,
            "DP_ACCOUNTANT": "prv",
            "DROPOUT_HARD_DEADLINE": 180.0,
            "ROUND_TIMEOUT": 1800.0,
        }
        for key, value in expected.items():
            self.assertEqual(settings[key]["value"], value, key)

        invalid = self.client.post(
            "/api/admin/settings",
            json={"values": {
                "TRAIN_RATIO": 0.6,
                "VALIDATION_RATIO": 0.2,
                "TEST_RATIO": 0.1,
            }},
            headers=headers,
        )
        self.assertEqual(invalid.status_code, 400)

    def test_active_experiment_locks_training_config(self):
        db = self.SessionLocal()
        db.add(ExperimentRun(run_id="run_lock_1", experiment_name="exp", status="RUNNING"))
        db.commit()
        db.close()

        res = self.client.put(
            "/api/admin/system-config",
            json={"updates": {"NUM_ROUNDS": 5}},
            headers={"Authorization": f"Bearer {self.admin_tok}"},
        )
        self.assertEqual(res.status_code, 409)

    def test_hospital_deactivation_safeguards_and_reactivation(self):
        db = self.SessionLocal()
        tok = generate_agent_token()
        agent = ClientAgent(
            hospital_id=self.hosp_a_id,
            agent_name="laptop_a",
            agent_token_hash=hash_agent_token(tok),
            status="idle",
        )
        db.add(agent)
        db.commit()
        db.refresh(agent)

        # Active experiment blocks deactivation
        db.add(ExperimentRun(run_id="run_active_h", experiment_name="exp", status="RUNNING"))
        db.add(ExperimentParticipant(run_id="run_active_h", hospital_code="HOSP_A"))
        db.commit()
        db.close()

        r_block = self.client.post(
            f"/api/admin/hospitals/{self.hosp_a_id}/deactivate",
            headers={"Authorization": f"Bearer {self.admin_tok}"},
        )
        self.assertEqual(r_block.status_code, 409)

        # Complete experiment, now deactivation succeeds and revokes agent
        db = self.SessionLocal()
        run = db.query(ExperimentRun).filter(ExperimentRun.run_id == "run_active_h").first()
        run.status = "COMPLETED"
        db.commit()
        db.close()

        r_deact = self.client.post(
            f"/api/admin/hospitals/{self.hosp_a_id}/deactivate",
            headers={"Authorization": f"Bearer {self.admin_tok}"},
        )
        self.assertEqual(r_deact.status_code, 200)
        self.assertFalse(r_deact.json()["is_active"])
        self.assertEqual(r_deact.json()["revoked_agents"], 1)

        # Reactivate hospital: revoked agent remains revoked
        r_react = self.client.post(
            f"/api/admin/hospitals/{self.hosp_a_id}/reactivate",
            headers={"Authorization": f"Bearer {self.admin_tok}"},
        )
        self.assertEqual(r_react.status_code, 200)
        self.assertTrue(r_react.json()["is_active"])

        db = self.SessionLocal()
        ag = db.query(ClientAgent).filter(ClientAgent.hospital_id == self.hosp_a_id).first()
        self.assertEqual(ag.status, "revoked")
        self.assertIsNotNone(ag.revoked_at)
        db.close()

    def test_hospital_permanent_deletion_removes_associated_records(self):
        db = self.SessionLocal()
        hospital_user = db.query(User).filter(User.username == "p3d_hosp").first()
        agent = ClientAgent(
            hospital_id=self.hosp_a_id,
            agent_name="laptop_delete",
            agent_token_hash=hash_agent_token(generate_agent_token()),
            status="idle",
        )
        db.add(agent)
        db.flush()
        active_session = AgentSession(
            agent_id=agent.id,
            session_id="active-session-delete",
            status="active",
        )
        audit_log = AuditLog(
            event_type=AuditEventType.SYSTEM_EVENT,
            description="Hospital-related audit record",
            user_id=hospital_user.id,
            hospital_id=self.hosp_a_id,
        )
        db.add_all([
            active_session,
            audit_log,
            TrainingRound(hospital_id=self.hosp_a_id, round_number=1),
            ModelUpdate(hospital_id=self.hosp_a_id, round_number=1),
            UnlearningRequest(
                request_id="delete-test-request",
                hospital_id=self.hosp_a_id,
                reason="Test request",
            ),
            HospitalModelSync(
                hospital_id=self.hosp_a_id,
                model_version="delete-test-model",
            ),
            ExperimentParticipant(run_id="completed_run", hospital_code="HOSP_A"),
        ])
        db.commit()
        audit_id = audit_log.id
        hospital_user_id = hospital_user.id
        agent_id = agent.id
        db.close()

        headers = {"Authorization": f"Bearer {self.admin_tok}"}
        blocked = self.client.delete(f"/api/admin/hospitals/{self.hosp_a_id}", headers=headers)
        self.assertEqual(blocked.status_code, 409)

        db = self.SessionLocal()
        db.query(AgentSession).filter(AgentSession.session_id == "active-session-delete").update(
            {"status": "disconnected"}
        )
        db.commit()
        db.close()

        deleted = self.client.delete(f"/api/admin/hospitals/{self.hosp_a_id}", headers=headers)
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json()["deleted_users"], 1)
        self.assertEqual(deleted.json()["deleted_agents"], 1)

        db = self.SessionLocal()
        self.assertIsNone(db.query(Hospital).filter(Hospital.id == self.hosp_a_id).first())
        self.assertIsNone(db.query(User).filter(User.id == hospital_user_id).first())
        self.assertIsNone(db.query(ClientAgent).filter(ClientAgent.id == agent_id).first())
        self.assertEqual(db.query(AgentSession).count(), 0)
        self.assertEqual(db.query(TrainingRound).count(), 0)
        self.assertEqual(db.query(ModelUpdate).count(), 0)
        self.assertEqual(db.query(UnlearningRequest).count(), 0)
        self.assertEqual(db.query(HospitalModelSync).count(), 0)
        self.assertEqual(db.query(ExperimentParticipant).count(), 0)
        preserved_audit = db.query(AuditLog).filter(AuditLog.id == audit_id).first()
        self.assertIsNotNone(preserved_audit)
        self.assertIsNone(preserved_audit.hospital_id)
        self.assertIsNone(preserved_audit.user_id)
        db.close()


if __name__ == "__main__":
    unittest.main()
