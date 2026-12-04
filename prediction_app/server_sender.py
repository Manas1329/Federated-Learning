"""Send a final global checkpoint to configured hospital receivers."""

import argparse
import hashlib
import hmac
import json
import logging
import socket
import ssl
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from prediction_app.config import DEFAULT_CONFIG_PATH, load_config
from prediction_app.model_io import load_model, transfer_metadata
from prediction_app.receiver import CHUNK_SIZE, _read_line


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for block in iter(lambda: model_file.read(CHUNK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def _tls_context(config: dict[str, Any], config_path: Path) -> ssl.SSLContext | None:
    tls = config["tls"]
    if not tls.get("enabled"):
        return None
    ca_certificate = tls.get("ca_certificate")
    if not ca_certificate:
        raise ValueError(
            "TLS is enabled but tls.ca_certificate is not configured for the sender."
        )
    ca_path = Path(ca_certificate).expanduser()
    if not ca_path.is_absolute():
        ca_path = config_path.parent / ca_path
    return ssl.create_default_context(cafile=str(ca_path.resolve()))


def send_model_to_hospital(
    model_path: Path,
    host: str,
    port: int,
    secret: str,
    metadata: dict[str, Any],
    retries: int = 3,
    retry_delay_seconds: float = 2,
    tls_context: ssl.SSLContext | None = None,
) -> tuple[bool, str]:
    model_path = Path(model_path)
    checksum = sha256_file(model_path)
    size = model_path.stat().st_size
    header = {
        "filename": model_path.name,
        "size": size,
        "sha256": checksum,
        "metadata": metadata,
    }
    last_error = "No transfer attempt was made."
    for attempt in range(1, retries + 1):
        try:
            with socket.create_connection((host, port), timeout=10) as raw_connection:
                connection: socket.socket
                if tls_context is not None:
                    connection = tls_context.wrap_socket(
                        raw_connection, server_hostname=host
                    )
                else:
                    connection = raw_connection
                connection.settimeout(60)
                challenge_line = _read_line(connection, 256).decode("ascii")
                protocol, nonce_hex = challenge_line.split(" ", 1)
                if protocol != "FLPRED1":
                    raise ConnectionError("Hospital receiver uses an unknown protocol.")
                nonce = bytes.fromhex(nonce_hex)
                response = hmac.new(
                    secret.encode("utf-8"), b"auth:" + nonce, hashlib.sha256
                ).hexdigest()
                connection.sendall(response.encode("ascii") + b"\n")
                auth_status = _read_line(connection, 256)
                if auth_status != b"AUTH_OK":
                    return False, "Hospital rejected application authentication."

                canonical_header = json.dumps(
                    header,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8")
                signed_header = dict(header)
                signed_header["signature"] = hmac.new(
                    secret.encode("utf-8"),
                    b"header:" + nonce + canonical_header,
                    hashlib.sha256,
                ).hexdigest()
                connection.sendall(
                    json.dumps(signed_header, separators=(",", ":")).encode("utf-8")
                    + b"\n"
                )
                if _read_line(connection, 256) != b"READY":
                    return False, "Hospital rejected the model transfer header."
                with model_path.open("rb") as model_file:
                    while True:
                        block = model_file.read(CHUNK_SIZE)
                        if not block:
                            break
                        connection.sendall(block)
                result_line = _read_line(connection, 4096)
                result = json.loads(result_line.decode("utf-8"))
                if not isinstance(result, dict) or not result.get("ok"):
                    return False, str(result.get("error", "Hospital rejected the model."))
                return True, f"received as {result.get('filename', model_path.name)}"
        except (OSError, ssl.SSLError, ValueError, ConnectionError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(retry_delay_seconds)
    return False, f"failed after {retries} attempt(s): {last_error}"


def deliver_to_hospitals(model_path: Path, config_path: Path) -> int:
    config, config_path = load_config(config_path)
    model_path = Path(model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Final model checkpoint does not exist: {model_path}")
    if model_path.suffix.lower() != ".pth":
        raise ValueError("Final model checkpoint must be a .pth file.")
    load_model(model_path, "cpu")
    metadata = transfer_metadata(model_path)
    hospitals = config["hospital_ips"]
    if not hospitals:
        print("No hospital_ips are configured; no model deliveries attempted.")
        return 0

    port = config["receiver_port"]
    retries = int(config["sender_retries"])
    retry_delay = float(config["sender_retry_delay_seconds"])
    if retries < 1:
        raise ValueError("sender_retries must be at least 1.")
    tls_context = _tls_context(config, config_path)
    log_path = config_path.parent / "delivery.log"
    logger = logging.getLogger("prediction_app.delivery")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    log_handler = logging.FileHandler(log_path, encoding="utf-8")
    log_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    )
    logger.addHandler(log_handler)
    failures = 0
    try:
        for hospital in hospitals:
            ok, message = send_model_to_hospital(
                model_path=model_path,
                host=hospital,
                port=port,
                secret=config["transfer_secret"],
                metadata=metadata,
                retries=retries,
                retry_delay_seconds=retry_delay,
                tls_context=tls_context,
            )
            outcome = "SUCCESS" if ok else "FAILED"
            report = f"[{outcome}] {hospital}:{port} - {message}"
            print(report)
            logger.info("%s model=%s result=%s", hospital, model_path.name, message)
            failures += not ok
    finally:
        logger.removeHandler(log_handler)
        log_handler.close()
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Final .pth checkpoint")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="JSON configuration shared with the receiver",
    )
    args = parser.parse_args(argv)
    try:
        return deliver_to_hospitals(args.model, args.config)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Model delivery could not start: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
