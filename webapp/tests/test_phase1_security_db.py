import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from webapp.core.config import _resolve_secret_key, settings
from webapp.core.security import (
    create_access_token,
    decode_access_token,
    get_password_hash,
    verify_password,
    generate_agent_token,
    hash_agent_token,
    verify_agent_token,
    create_ws_ticket,
    consume_ws_ticket,
)
from webapp.database.connection import Base, get_db
from webapp.database.migrations import run_safe_migrations
from webapp.models.db_models import (
    User,
    UserRole,
    Hospital,
    ClientAgent,
    AgentSession,
    ExperimentRun,
)
from webapp.main import app


class TestPhase1SecurityAndDB(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_phase1.db"
        self.engine = create_engine(
            f"sqlite:///{self.db_path.as_posix()}",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(bind=self.engine)
        self.TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)

        def override_get_db():
            db = self.TestingSessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

        # Seed test hospitals & users
        db = self.TestingSessionLocal()
        self.hosp_a = Hospital(name="Hospital A", code="HOSP_A", is_active=True)
        self.hosp_b = Hospital(name="Hospital B", code="HOSP_B", is_active=True)
        db.add_all([self.hosp_a, self.hosp_b])
        db.commit()
        db.refresh(self.hosp_a)
        db.refresh(self.hosp_b)

        self.admin_user = User(
            username="admin_test",
            email="admin@test.local",
            hashed_password=get_password_hash("AdminPass!123"),
            full_name="Admin Test",
            role=UserRole.ADMIN,
            is_active=True,
        )
        self.user_a = User(
            username="hosp_a_user",
            email="a@test.local",
            hashed_password=get_password_hash("HospAPass!123"),
            full_name="Hospital A User",
            role=UserRole.HOSPITAL,
            hospital_id=self.hosp_a.id,
            is_active=True,
        )
        self.user_b = User(
            username="hosp_b_user",
            email="b@test.local",
            hashed_password=get_password_hash("HospBPass!123"),
            full_name="Hospital B User",
            role=UserRole.HOSPITAL,
            hospital_id=self.hosp_b.id,
            is_active=True,
        )
        db.add_all([self.admin_user, self.user_a, self.user_b])
        db.commit()
        self.hosp_a_id = self.hosp_a.id
        self.hosp_b_id = self.hosp_b.id
        db.close()

    def tearDown(self):
        app.dependency_overrides.clear()
        self.engine.dispose()
        self.temp_dir.cleanup()

    def _login(self, username: str, password: str) -> str:
        res = self.client.post("/api/auth/login", json={"username": username, "password": password})
        self.assertEqual(res.status_code, 200)
        return res.json()["access_token"]

    # ------------------------------------------------------------------
    # 1. Authentication & Config Hardening
    # ------------------------------------------------------------------
    def test_valid_and_invalid_login(self):
        token = self._login("admin_test", "AdminPass!123")
        self.assertTrue(len(token) > 20)

        bad = self.client.post("/api/auth/login", json={"username": "admin_test", "password": "wrong_password_123"})
        self.assertEqual(bad.status_code, 401)

    def test_password_hashing_and_verification(self):
        hashed = get_password_hash("Secret123!")
        self.assertNotEqual(hashed, "Secret123!")
        self.assertTrue(verify_password("Secret123!", hashed))
        self.assertFalse(verify_password("Wrong!", hashed))

    def test_expired_and_invalid_token(self):
        expired = create_access_token(
            {"sub": "admin_test", "role": "admin"},
            expires_delta=timedelta(seconds=-10),
        )
        self.assertIsNone(decode_access_token(expired))
        self.assertIsNone(decode_access_token("not.a.valid.jwt"))

    def test_missing_production_secret_raises(self):
        old_env = os.environ.get("APP_ENV")
        old_sec = os.environ.get("SECRET_KEY")
        try:
            os.environ["APP_ENV"] = "production"
            os.environ.pop("SECRET_KEY", None)
            with self.assertRaises(RuntimeError):
                _resolve_secret_key()
        finally:
            if old_env is not None:
                os.environ["APP_ENV"] = old_env
            else:
                os.environ.pop("APP_ENV", None)
            if old_sec is not None:
                os.environ["SECRET_KEY"] = old_sec

    # ------------------------------------------------------------------
    # 2. Authorization & Hospital Isolation
    # ------------------------------------------------------------------
    def test_admin_and_hospital_authorization(self):
        admin_tok = self._login("admin_test", "AdminPass!123")
        hosp_a_tok = self._login("hosp_a_user", "HospAPass!123")

        # Admin can access admin endpoints
        r_admin = self.client.get("/api/admin/hospitals", headers={"Authorization": f"Bearer {admin_tok}"})
        self.assertEqual(r_admin.status_code, 200)

        # Hospital A denied admin endpoints
        r_forbid = self.client.get("/api/admin/hospitals", headers={"Authorization": f"Bearer {hosp_a_tok}"})
        self.assertEqual(r_forbid.status_code, 403)

        # Hospital A can access its own profile
        r_prof = self.client.get("/api/hospital/profile", headers={"Authorization": f"Bearer {hosp_a_tok}"})
        self.assertEqual(r_prof.status_code, 200)
        self.assertEqual(r_prof.json()["code"], "HOSP_A")

        # A browser-supplied hospital ID must not change the authenticated scope.
        r_other_hospital = self.client.get(
            f"/api/hospital/profile?hospital_id={self.hosp_b_id}",
            headers={"Authorization": f"Bearer {hosp_a_tok}"},
        )
        self.assertEqual(r_other_hospital.status_code, 200)
        self.assertEqual(r_other_hospital.json()["code"], "HOSP_A")
        self.assertNotEqual(r_other_hospital.json()["id"], self.hosp_b_id)

    def test_create_hospital_normalizes_blank_optional_user_emails(self):
        admin_tok = self._login("admin_test", "AdminPass!123")
        for index, email in enumerate(("", "   "), start=1):
            payload = {
                "name": f"New Hospital {index}",
                "code": f"NEW_HOSP_{index}",
                "admin_username": f"new_hospital_user_{index}",
                "admin_password": "HospitalPass!123",
                "admin_full_name": f"Hospital User {index}",
                "admin_email": email,
            }
            response = self.client.post(
                "/api/admin/hospitals",
                headers={"Authorization": f"Bearer {admin_tok}"},
                json=payload,
            )
            self.assertEqual(response.status_code, 200, response.text)

        db = self.TestingSessionLocal()
        created_users = (
            db.query(User)
            .filter(User.username.in_(["new_hospital_user_1", "new_hospital_user_2"]))
            .all()
        )
        self.assertEqual(len(created_users), 2)
        self.assertTrue(all(user.email is None for user in created_users))
        db.close()

        duplicate_email_payload = {
            "name": "Email Collision Hospital",
            "code": "EMAIL_COLLISION",
            "admin_username": "email_collision_user",
            "admin_password": "HospitalPass!123",
            "admin_full_name": "Email Collision User",
            "admin_email": "a@test.local",
        }
        duplicate_response = self.client.post(
            "/api/admin/hospitals",
            headers={"Authorization": f"Bearer {admin_tok}"},
            json=duplicate_email_payload,
        )
        self.assertEqual(duplicate_response.status_code, 400)
        self.assertEqual(duplicate_response.json()["detail"], "Email already taken")

    # ------------------------------------------------------------------
    # 3. WebSocket Security & Single-Use Tickets
    # ------------------------------------------------------------------
    def test_ws_ticket_single_use_and_isolation(self):
        hosp_a_tok = self._login("hosp_a_user", "HospAPass!123")
        admin_tok = self._login("admin_test", "AdminPass!123")

        # Issue single-use ticket for Hospital A
        t_res = self.client.post("/api/auth/ws-ticket", headers={"Authorization": f"Bearer {hosp_a_tok}"})
        self.assertEqual(t_res.status_code, 200)
        ticket = t_res.json()["ticket"]

        # Hospital A cannot connect to Hospital B's WebSocket
        with self.assertRaises(Exception):
            with self.client.websocket_connect(f"/ws/hospital/{self.hosp_b_id}?ticket={ticket}") as ws:
                ws.receive_json()

        # Ticket was consumed and cannot be reused
        self.assertIsNone(consume_ws_ticket(ticket))

        # Hospital A cannot connect to Admin WebSocket
        t_res2 = self.client.post("/api/auth/ws-ticket", headers={"Authorization": f"Bearer {hosp_a_tok}"})
        ticket2 = t_res2.json()["ticket"]
        with self.assertRaises(Exception):
            with self.client.websocket_connect(f"/ws/admin?ticket={ticket2}") as ws:
                ws.receive_json()

        # Admin can connect to Admin WebSocket with valid ticket
        t_admin = self.client.post("/api/auth/ws-ticket", headers={"Authorization": f"Bearer {admin_tok}"}).json()["ticket"]
        with self.client.websocket_connect(f"/ws/admin?ticket={t_admin}") as ws:
            msg = ws.receive_json()
            self.assertEqual(msg["type"], "welcome")
            self.assertEqual(msg["scope"], "admin")

    # ------------------------------------------------------------------
    # 4. Agent Credentials
    # ------------------------------------------------------------------
    def test_agent_credential_lifecycle(self):
        plain = generate_agent_token()
        token_hash = hash_agent_token(plain)
        self.assertNotEqual(plain, token_hash)
        self.assertTrue(verify_agent_token(plain, token_hash))
        self.assertFalse(verify_agent_token("wrong_token", token_hash))

        db = self.TestingSessionLocal()
        agent = ClientAgent(
            hospital_id=self.hosp_a_id,
            agent_name="laptop_a",
            agent_token_hash=token_hash,
            status="idle",
        )
        db.add(agent)
        db.commit()
        db.refresh(agent)

        # Plaintext is never stored
        stored = db.query(ClientAgent).filter(ClientAgent.id == agent.id).first()
        self.assertNotEqual(stored.agent_token_hash, plain)
        self.assertEqual(stored.hospital_id, self.hosp_a_id)

        # Revocation
        stored.revoked_at = datetime.utcnow()
        stored.status = "revoked"
        db.commit()
        self.assertIsNotNone(stored.revoked_at)
        db.close()

    # ------------------------------------------------------------------
    # 5. Safe Database Migration
    # ------------------------------------------------------------------
    def test_safe_migration_idempotent_and_preserves_data(self):
        created_first = run_safe_migrations(self.engine)
        created_second = run_safe_migrations(self.engine)
        self.assertEqual(created_second, [])

        insp = inspect(self.engine)
        tables = set(insp.get_table_names())
        self.assertIn("client_agents", tables)
        self.assertIn("agent_sessions", tables)
        self.assertIn("experiment_runs", tables)

        db = self.TestingSessionLocal()
        self.assertEqual(db.query(User).count(), 3)
        self.assertEqual(db.query(Hospital).count(), 2)
        db.close()


if __name__ == "__main__":
    unittest.main()
