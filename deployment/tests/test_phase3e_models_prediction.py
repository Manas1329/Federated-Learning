import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from deployment.agent.local_predictor import LocalHospitalPredictor, compute_sha256
from federated_healthcare.src.model import ChestCNN
from webapp.core.security import generate_agent_token, hash_agent_token
from webapp.database.connection import Base, get_db
from webapp.main import app
from webapp.models.db_models import ApprovedModelPackage, ClientAgent, Hospital


class TestPhase3EModelsAndPrediction(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.db_path = self.root / "test_phase3e.db"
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

        # Create a valid ChestCNN checkpoint
        self.model_path = self.root / "approved_v1.pth"
        torch.save(ChestCNN().state_dict(), str(self.model_path))
        self.checksum = compute_sha256(self.model_path)

        db = self.SessionLocal()
        self.hosp = Hospital(name="Hospital A", code="HOSP_A", is_active=True)
        db.add(self.hosp)
        db.commit()
        db.refresh(self.hosp)

        self.token = generate_agent_token()
        self.agent = ClientAgent(
            hospital_id=self.hosp.id,
            agent_name="laptop_a",
            agent_token_hash=hash_agent_token(self.token),
            status="idle",
        )
        db.add(self.agent)

        db.add(
            ApprovedModelPackage(
                model_version="v1.0.0",
                run_id="run_001",
                file_path=str(self.model_path),
                checksum_sha256=self.checksum,
                preprocessing_json=json.dumps({"grayscale": 1, "size": [128, 128]}),
                class_mapping_json=json.dumps({"NORMAL": 0, "PNEUMONIA": 1}),
                approval_status="approved",
            )
        )
        db.add(
            ApprovedModelPackage(
                model_version="v0.9.0-rejected",
                run_id="run_000",
                file_path=str(self.model_path),
                checksum_sha256=self.checksum,
                preprocessing_json="{}",
                class_mapping_json="{}",
                approval_status="rejected",
            )
        )
        db.commit()
        db.close()

    def tearDown(self):
        app.dependency_overrides.clear()
        self.engine.dispose()
        self.temp_dir.cleanup()

    def test_approved_model_distribution_and_rejection_guard(self):
        res = self.client.get("/api/agent/models/approved", headers={"X-Agent-Token": self.token})
        self.assertEqual(res.status_code, 200)
        versions = [m["model_version"] for m in res.json()]
        self.assertIn("v1.0.0", versions)
        self.assertNotIn("v0.9.0-rejected", versions)

        # Download approved model
        dl = self.client.get("/api/agent/models/approved/v1.0.0/download", headers={"X-Agent-Token": self.token})
        self.assertEqual(dl.status_code, 200)
        self.assertEqual(dl.headers.get("x-model-checksum"), self.checksum)

        # Rejected model cannot be downloaded
        dl_rej = self.client.get(
            "/api/agent/models/approved/v0.9.0-rejected/download",
            headers={"X-Agent-Token": self.token},
        )
        self.assertEqual(dl_rej.status_code, 404)

        # Sync status reporting
        sync = self.client.post(
            "/api/agent/models/sync-status",
            json={"model_version": "v1.0.0", "status": "installed", "checksum_verified": True},
            headers={"X-Agent-Token": self.token},
        )
        self.assertEqual(sync.status_code, 200)

    def test_local_predictor_checksum_inference_and_history(self):
        predictor = LocalHospitalPredictor(
            models_cache_dir=self.root / "cache",
            history_file=self.root / "local_history.json",
        )

        # Corrupted checksum must fail
        with self.assertRaises(ValueError):
            predictor.verify_and_load_model(self.model_path, "0" * 64, "v1.0.0")

        # Valid checksum loads cleanly
        predictor.verify_and_load_model(self.model_path, self.checksum, "v1.0.0")

        # Valid local X-ray image
        img_path = self.root / "sample_xray.png"
        Image.new("L", (128, 128), 120).save(img_path)

        result = predictor.predict_image(img_path)
        self.assertIn(result["predicted_class"], ("NORMAL", "PNEUMONIA"))
        self.assertAlmostEqual(result["confidence_normal"] + result["confidence_pneumonia"], 1.0, places=3)
        self.assertEqual(result["model_version"], "v1.0.0")
        self.assertEqual(len(predictor.get_history()), 1)

        # Invalid image fails
        bad_img = self.root / "bad.png"
        bad_img.write_bytes(b"not_an_image")
        with self.assertRaises(ValueError):
            predictor.predict_image(bad_img)

        # Clear local history
        predictor.clear_history()
        self.assertEqual(len(predictor.get_history()), 0)


if __name__ == "__main__":
    unittest.main()
