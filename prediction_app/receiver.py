"""Authenticated, chunked TCP receiver for newly trained model checkpoints."""

import hashlib
import hmac
import json
import os
import secrets
import shutil
import socket
import ssl
import threading
import time
from pathlib import Path
from typing import Any, Callable

from prediction_app.model_io import load_model

CHUNK_SIZE = 1024 * 1024
MAX_HEADER_BYTES = 16 * 1024
MAX_MODEL_BYTES = 2 * 1024 * 1024 * 1024
ProgressCallback = Callable[[dict[str, Any]], None]


def _read_line(connection: socket.socket, limit: int) -> bytes:
    result = bytearray()
    while len(result) <= limit:
        byte = connection.recv(1)
        if not byte:
            raise ConnectionError("Connection closed before the request was complete.")
        if byte == b"\n":
            return bytes(result)
        result.extend(byte)
    raise ValueError("Transfer protocol line exceeded its size limit.")


class ModelReceiver:
    def __init__(
        self,
        host: str,
        port: int,
        secret: str,
        received_directory: Path,
        device_preference: str = "auto",
        progress_callback: ProgressCallback | None = None,
        tls_config: dict[str, Any] | None = None,
    ) -> None:
        if len(secret.encode("utf-8")) < 16:
            raise ValueError("Transfer secret must contain at least 16 UTF-8 bytes.")
        self.host = host
        self.port = port
        self.secret = secret.encode("utf-8")
        self.received_directory = Path(received_directory)
        self.device_preference = device_preference
        self.progress_callback = progress_callback
        self.tls_config = tls_config or {}
        self._stop_event = threading.Event()
        self._listener: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self.bound_port: int | None = None

    def start(self) -> None:
        self.received_directory.mkdir(parents=True, exist_ok=True)
        if self.tls_config.get("enabled"):
            certificate = self.tls_config.get("certificate")
            private_key = self.tls_config.get("private_key")
            if not certificate or not private_key:
                raise ValueError(
                    "TLS is enabled but certificate and private_key are not configured."
                )
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(str(certificate), str(private_key))
            self._ssl_context: ssl.SSLContext | None = context
        else:
            self._ssl_context = None

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((self.host, self.port))
            listener.listen(8)
            listener.settimeout(0.5)
        except OSError:
            listener.close()
            raise
        self._listener = listener
        self.bound_port = listener.getsockname()[1]
        self._thread = threading.Thread(
            target=self._serve,
            name="prediction-model-receiver",
            daemon=True,
        )
        self._thread.start()
        self._emit("listening", host=self.host, port=self.bound_port)

    def stop(self) -> None:
        self._stop_event.set()
        if self._listener is not None:
            self._listener.close()
            self._listener = None
        if self._thread is not None:
            self._thread.join(timeout=3)

    def _emit(self, event: str, **details: Any) -> None:
        if self.progress_callback is not None:
            self.progress_callback({"event": event, **details})

    def _serve(self) -> None:
        while not self._stop_event.is_set():
            listener = self._listener
            if listener is None:
                return
            try:
                connection, address = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                if not self._stop_event.is_set():
                    self._emit("error", message="Receiver socket stopped unexpectedly.")
                return
            try:
                connection.settimeout(60)
                if self._ssl_context is not None:
                    connection = self._ssl_context.wrap_socket(
                        connection, server_side=True
                    )
                self._receive(connection, address)
            except (OSError, ssl.SSLError, ValueError, RuntimeError) as exc:
                self._emit("error", message=f"Transfer from {address[0]} failed: {exc}")
            finally:
                try:
                    connection.close()
                except OSError:
                    pass

    def _receive(
        self,
        connection: socket.socket,
        address: tuple[str, int],
    ) -> None:
        nonce = secrets.token_bytes(32)
        connection.sendall(b"FLPRED1 " + nonce.hex().encode("ascii") + b"\n")
        auth_line = _read_line(connection, 256)
        expected = hmac.new(
            self.secret, b"auth:" + nonce, hashlib.sha256
        ).hexdigest()
        supplied = auth_line.decode("ascii", errors="replace")
        if not hmac.compare_digest(supplied, expected):
            connection.sendall(b"AUTH_FAILED\n")
            raise PermissionError("Application authentication failed.")
        connection.sendall(b"AUTH_OK\n")

        header_bytes = _read_line(connection, MAX_HEADER_BYTES)
        try:
            header = json.loads(header_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid transfer header: {exc}") from exc
        if not isinstance(header, dict):
            raise ValueError("Transfer header must be a JSON object.")
        signature = header.pop("signature", None)
        if not isinstance(signature, str):
            raise PermissionError("Transfer header is missing its authentication signature.")
        canonical_header = json.dumps(
            header,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        expected_signature = hmac.new(
            self.secret,
            b"header:" + nonce + canonical_header,
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(signature, expected_signature):
            raise PermissionError("Transfer header authentication failed.")
        filename = header.get("filename")
        size = header.get("size")
        checksum = header.get("sha256")
        metadata = header.get("metadata", {})
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).name != filename
            or any(character in filename for character in "/\\:")
            or not filename.lower().endswith(".pth")
        ):
            raise ValueError("Transfer filename must be a plain .pth filename.")
        if isinstance(size, bool) or not isinstance(size, int) or not 0 < size <= MAX_MODEL_BYTES:
            raise ValueError("Transfer size is invalid or exceeds the 2 GiB limit.")
        if not isinstance(checksum, str) or len(checksum) != 64:
            raise ValueError("Transfer SHA-256 checksum is invalid.")
        if not isinstance(metadata, dict):
            raise ValueError("Transfer metadata must be a JSON object.")

        self.received_directory.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.received_directory).free < size:
            raise OSError("Insufficient disk space for the incoming model.")
        part_path = self.received_directory / (
            f".{Path(filename).stem}.{secrets.token_hex(8)}.part"
        )
        digest = hashlib.sha256()
        received = 0
        connection.sendall(b"READY\n")
        try:
            with part_path.open("xb") as model_file:
                while received < size:
                    block = connection.recv(min(CHUNK_SIZE, size - received))
                    if not block:
                        raise ConnectionError(
                            f"Transfer interrupted after {received} of {size} bytes."
                        )
                    model_file.write(block)
                    digest.update(block)
                    received += len(block)
                    self._emit(
                        "progress",
                        filename=filename,
                        received=received,
                        total=size,
                    )
                model_file.flush()
                os.fsync(model_file.fileno())

            actual_checksum = digest.hexdigest()
            if not hmac.compare_digest(actual_checksum, checksum.lower()):
                raise ValueError("SHA-256 checksum mismatch; incoming model rejected.")
            load_model(
                part_path,
                self.device_preference,
                require_pth_extension=False,
            )
            destination = self._unique_destination(filename)
            os.replace(part_path, destination)
        except Exception:
            part_path.unlink(missing_ok=True)
            raise

        self._emit(
            "received",
            filename=destination.name,
            path=str(destination),
            metadata=metadata,
            source=address[0],
        )
        response = {
            "ok": True,
            "filename": destination.name,
            "sha256": actual_checksum,
        }
        connection.sendall(json.dumps(response).encode("utf-8") + b"\n")

    def _unique_destination(self, filename: str) -> Path:
        candidate = self.received_directory / filename
        if not candidate.exists():
            return candidate
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        suffix = secrets.token_hex(3)
        return candidate.with_name(
            f"{candidate.stem}_received_{timestamp}_{suffix}{candidate.suffix}"
        )
