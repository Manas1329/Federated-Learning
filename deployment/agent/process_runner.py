import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

from deployment.shared.config import FL_CLIENT_SCRIPT, FL_SRC_DIR, PROJECT_ROOT
from deployment.shared.protocol import StartClientPayload


class LocalClientRunner:
    """Safely spawns and monitors federated_healthcare/src/client.py locally."""

    def __init__(
        self,
        client_name: str,
        data_path: str,
        on_log: Optional[Callable[[str], None]] = None,
    ):
        self.client_name = client_name
        self.data_path = data_path
        self.on_log = on_log
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def start(self, payload: StartClientPayload) -> subprocess.Popen:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("Local FL client is already running")

            env = os.environ.copy()
            pp = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{PROJECT_ROOT}{os.pathsep}{FL_SRC_DIR}" + (f"{os.pathsep}{pp}" if pp else "")
            env["CLIENT_NAME"] = self.client_name
            if self.data_path:
                dp = Path(self.data_path)
                if not dp.is_absolute():
                    cwd_cand = (Path.cwd() / dp).resolve()
                    root_cand = (PROJECT_ROOT / dp).resolve()
                    dp = cwd_cand if cwd_cand.exists() else root_cand
                env["DATA_PATH"] = str(dp)
            env["SERVER_ADDRESS"] = payload.server_address
            env["RUN_ID"] = payload.run_id
            env["NUM_ROUNDS"] = str(payload.num_rounds)
            env["LOCAL_EPOCHS"] = str(payload.local_epochs)
            env["BATCH_SIZE"] = str(payload.batch_size)
            env["USE_DP"] = "1" if payload.use_dp else "0"
            env["USE_QUANTIZATION"] = "1" if payload.use_quantization else "0"

            proc = subprocess.Popen(
                [sys.executable, str(FL_CLIENT_SCRIPT)],
                cwd=str(PROJECT_ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            self._proc = proc

        if proc.stdout:
            threading.Thread(target=self._read_output, args=(proc,), daemon=True).start()
        return proc

    def _read_output(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            if self.on_log:
                self.on_log(line)
        proc.stdout.close()

    def stop(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
