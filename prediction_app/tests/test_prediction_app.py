import hashlib
import hmac
import json
import socket
import tempfile
import threading
import unittest
from pathlib import Path
import shutil

import torch
from PIL import Image

from federated_healthcare.src.model import ChestCNN
from prediction_app.config import load_config
from prediction_app.model_io import (
    EVALUATION_TRANSFORM,
    discover_models,
    load_model,
    predict,
)
from prediction_app.receiver import ModelReceiver
from prediction_app.server_sender import deliver_to_hospitals, send_model_to_hospital


class PredictionApplicationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.models_directory = self.root / "models"
        self.received_directory = self.models_directory / "received"
        self.models_directory.mkdir()
        self.received_directory.mkdir()
        self.checkpoint_path = self.models_directory / "fixture.pth"
        model = ChestCNN()
        torch.save(
            {
                "state_dict": model.state_dict(),
                "metadata": {"run_id": "test-run", "final_round": 3},
                "timestamp": "test",
            },
            self.checkpoint_path,
        )
        del model

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_loads_project_checkpoint_format_and_raw_state_dict(self):
        _, metadata = load_model(self.checkpoint_path, "cpu")
        self.assertEqual(metadata["run_id"], "test-run")

        raw_path = self.models_directory / "raw.pth"
        raw_model = ChestCNN()
        torch.save(raw_model.state_dict(), raw_path)
        del raw_model
        _, raw_metadata = load_model(raw_path, "cpu")
        self.assertEqual(raw_metadata, {})

    def test_rejects_invalid_checkpoint_and_discovery_skips_it(self):
        invalid_path = self.models_directory / "invalid.pth"
        torch.save({"not_a_model": torch.ones(1)}, invalid_path)

        with self.assertRaisesRegex(ValueError, "incompatible"):
            load_model(invalid_path, "cpu")
        found, errors = discover_models(
            self.models_directory,
            self.received_directory,
            "cpu",
        )
        self.assertEqual(found, [self.checkpoint_path.resolve()])
        self.assertTrue(any("invalid.pth" in error for error in errors))

    def test_discovers_default_names_and_models_received_on_disk(self):
        default_names = (
            "global_model_a_pure.pth",
            "global_model_b_quantized.pth",
            "global_model_c_dp.pth",
        )
        for filename in default_names:
            shutil.copyfile(self.checkpoint_path, self.models_directory / filename)
        shutil.copyfile(
            self.checkpoint_path,
            self.received_directory / "new_global_model.pth",
        )

        found, errors = discover_models(
            self.models_directory,
            self.received_directory,
            "cpu",
        )
        found_names = {path.name for path in found}
        self.assertTrue(set(default_names).issubset(found_names))
        self.assertIn("new_global_model.pth", found_names)
        self.assertEqual(errors, [])

    def test_evaluation_preprocessing_and_local_prediction(self):
        image_path = self.root / "test-image.png"
        Image.new("RGB", (240, 160), color=(200, 80, 20)).save(image_path)
        with Image.open(image_path) as source:
            tensor = EVALUATION_TRANSFORM(source)
        assert isinstance(tensor, torch.Tensor)
        self.assertEqual(tuple(tensor.shape), (1, 128, 128))
        self.assertGreaterEqual(float(tensor.min()), 0)
        self.assertLessEqual(float(tensor.max()), 1)

        result = predict(self.checkpoint_path, image_path, "cpu")
        self.assertIn(result.predicted_class, ("NORMAL", "PNEUMONIA"))
        self.assertAlmostEqual(
            result.normal_probability + result.pneumonia_probability,
            1.0,
            places=5,
        )

    def test_transfer_validates_checkpoint_and_keeps_existing_files(self):
        started = threading.Event()
        received = threading.Event()
        receiver_events = []

        def on_event(event):
            receiver_events.append(event)
            if event["event"] == "listening":
                started.set()
            elif event["event"] == "received":
                received.set()

        receiver = ModelReceiver(
            host="127.0.0.1",
            port=0,
            secret="unit-test-shared-secret",
            received_directory=self.received_directory,
            device_preference="cpu",
            progress_callback=on_event,
        )
        receiver.start()
        try:
            self.assertTrue(started.wait(3))
            assert receiver.bound_port is not None
            sender_config_path = self.root / "sender-config.json"
            sender_config, _ = load_config(sender_config_path)
            sender_config["receiver_port"] = receiver.bound_port
            sender_config["hospital_ips"] = ["127.0.0.1"]
            sender_config["transfer_secret"] = "unit-test-shared-secret"
            sender_config_path.write_text(
                json.dumps(sender_config),
                encoding="utf-8",
            )
            self.assertEqual(
                deliver_to_hospitals(self.checkpoint_path, sender_config_path),
                0,
            )
            self.assertTrue(received.wait(3))
            transferred_path = self.received_directory / "fixture.pth"
            self.assertTrue(transferred_path.is_file())
            load_model(transferred_path, "cpu")
            self.assertTrue(any(e["event"] == "progress" for e in receiver_events))

            existing_path = self.received_directory / "fixture.pth"
            existing_bytes = existing_path.read_bytes()
            self.assertEqual(
                deliver_to_hospitals(self.checkpoint_path, sender_config_path),
                0,
            )
            self.assertEqual(existing_path.read_bytes(), existing_bytes)
            self.assertEqual(len(list(self.received_directory.glob("*.pth"))), 2)
        finally:
            receiver.stop()

    def test_interrupted_or_corrupted_transfer_does_not_replace_model(self):
        original_path = self.received_directory / "preserve.pth"
        original_path.write_bytes(b"existing model data")
        secret = "unit-test-shared-secret"
        receiver_errors = []
        transfer_failed = threading.Event()

        def on_event(event):
            if event["event"] == "error":
                receiver_errors.append(event["message"])
                transfer_failed.set()

        receiver = ModelReceiver(
            host="127.0.0.1",
            port=0,
            secret=secret,
            received_directory=self.received_directory,
            device_preference="cpu",
            progress_callback=on_event,
        )
        receiver.start()
        try:
            assert receiver.bound_port is not None
            for filename, payload, expected_size, checksum in (
                ("preserve.pth", b"corrupt model bytes", len(b"corrupt model bytes"), "0" * 64),
                (
                    "preserve.pth",
                    b"partial model",
                    len(b"partial model") + 10,
                    hashlib.sha256(b"partial model" + b"0123456789").hexdigest(),
                ),
            ):
                transfer_failed.clear()
                with socket.create_connection(
                    ("127.0.0.1", receiver.bound_port)
                ) as connection:
                    challenge = connection.recv(256).split()
                    nonce = bytes.fromhex(challenge[1].decode("ascii"))
                    auth = hmac.new(
                        secret.encode(), b"auth:" + nonce, hashlib.sha256
                    ).hexdigest()
                    connection.sendall(auth.encode("ascii") + b"\n")
                    self.assertEqual(connection.recv(32), b"AUTH_OK\n")
                    header = {
                        "filename": filename,
                        "size": expected_size,
                        "sha256": checksum,
                        "metadata": {},
                    }
                    canonical_header = json.dumps(
                        header,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                    ).encode("utf-8")
                    header["signature"] = hmac.new(
                        secret.encode(),
                        b"header:" + nonce + canonical_header,
                        hashlib.sha256,
                    ).hexdigest()
                    connection.sendall(
                        json.dumps(header).encode("utf-8") + b"\n"
                    )
                    self.assertEqual(connection.recv(32), b"READY\n")
                    connection.sendall(payload)
                    connection.shutdown(socket.SHUT_WR)
                self.assertTrue(transfer_failed.wait(3))

            self.assertEqual(original_path.read_bytes(), b"existing model data")
            self.assertEqual(list(self.received_directory.glob("*.part")), [])
            self.assertEqual(list(self.received_directory.glob("*.pth")), [original_path])
            self.assertTrue(any("SHA-256" in message for message in receiver_errors))
            self.assertTrue(any("interrupted" in message for message in receiver_errors))
        finally:
            receiver.stop()

    def test_sender_reports_an_unreachable_hospital(self):
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
        unused_port = probe.getsockname()[1]
        probe.close()

        ok, message = send_model_to_hospital(
            self.checkpoint_path,
            "127.0.0.1",
            unused_port,
            "unit-test-shared-secret",
            {},
            retries=1,
            retry_delay_seconds=0,
        )
        self.assertFalse(ok)
        self.assertIn("failed after 1 attempt", message)

    def test_config_generates_and_persists_authentication_secret(self):
        config_path = self.root / "hospital-config.json"
        config_path.write_text(
            json.dumps({"transfer_secret": ""}),
            encoding="utf-8",
        )
        config, _ = load_config(config_path)
        self.assertGreaterEqual(len(config["transfer_secret"]), 32)
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["transfer_secret"], config["transfer_secret"])

    def test_actual_repository_checkpoint_is_compatible_when_present(self):
        repository_checkpoint = (
            Path(__file__).resolve().parents[2]
            / "federated_healthcare"
            / "models"
            / "global_model_a_pure.pth"
        )
        if not repository_checkpoint.is_file():
            self.skipTest("Repository's example global checkpoint is not present.")
        _, metadata = load_model(repository_checkpoint, "cpu")
        self.assertIsInstance(metadata, dict)


if __name__ == "__main__":
    unittest.main()
