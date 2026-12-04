"""
unlearn_server.py
=================
Lightweight HTTP server that receives post-training unlearning requests
and routes them through an admin approval gate before executing the workflow.

Usage (run AFTER FL training has finished):
    cd src
    python unlearn_server.py
"""

import os
import sys
import json
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path

# Ensure src is importable regardless of cwd
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from env_config import load_environment_file

# Load .env consistently BEFORE reading env vars or importing unlearn_workflow
_LOADED_ENV_FILE = load_environment_file([
    Path.cwd() / ".env",
    SRC_DIR / ".env",
    SRC_DIR.parent / ".env",
    SRC_DIR.parent.parent / ".env",
])

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------
UNLEARN_PORT: int = int(os.environ.get("UNLEARN_PORT", "8765"))


def _get_known_clients() -> set:
    if "KNOWN_CLIENTS" in os.environ:
        return {c.strip() for c in os.environ["KNOWN_CLIENTS"].split(",") if c.strip()}
    from dacm import discover_clients
    return set(discover_clients())


KNOWN_CLIENTS: set = _get_known_clients()
_active_clients: set = set(KNOWN_CLIENTS)

_pending_request: dict = {}
_pending_lock = threading.Lock()
_unlearning_running = False


# -----------------------------------------------------------------------
# Validation
# -----------------------------------------------------------------------

def _validate_request(client_id: str) -> tuple[bool, str]:
    """Validate an incoming unlearning request."""
    global _unlearning_running, _pending_request

    if not client_id:
        return False, "Missing client_id in request body."

    if client_id not in KNOWN_CLIENTS:
        return False, (
            f"Unknown client '{client_id}'. "
            f"Known clients: {sorted(KNOWN_CLIENTS)}"
        )

    if client_id not in _active_clients:
        return False, (
            f"Client '{client_id}' has already been unlearned "
            f"and is no longer active."
        )

    if _unlearning_running:
        return False, (
            "Another unlearning operation is already running. "
            "Please wait for it to complete."
        )

    if _pending_request:
        pending_id = _pending_request.get("client_id", "?")
        return False, (
            f"A request for '{pending_id}' is already pending admin approval. "
            "Please resolve it before submitting a new request."
        )

    return True, "OK"


# -----------------------------------------------------------------------
# Admin approval (terminal prompt — modular, replaceable by dashboard)
# -----------------------------------------------------------------------

def _admin_approval_prompt(client_id: str) -> bool:
    """Block until the administrator types 'y' or 'n'."""
    print("\n")
    print("=" * 42)
    print("      UNLEARNING REQUEST RECEIVED      ")
    print("=" * 42)
    print(f"\n  Client: {client_id}")
    print(f"  Status: PENDING\n")

    while True:
        try:
            answer = input("  Accept request? [y/n]: ").strip().lower()
        except EOFError:
            answer = "n"

        if answer in ("y", "yes"):
            print(f"\n[ADMIN] Request ACCEPTED")
            print(f"[ADMIN] Target client: {client_id}")
            return True
        elif answer in ("n", "no"):
            print(f"\n[ADMIN] Request REJECTED")
            return False
        else:
            print("  Please enter 'y' or 'n'.")


# -----------------------------------------------------------------------
# Approval + workflow runner (runs in background thread)
# -----------------------------------------------------------------------

def _handle_approved_or_rejected(client_id: str):
    """Run the approval -> workflow sequence in a background thread."""
    global _pending_request, _unlearning_running, _active_clients

    accepted = _admin_approval_prompt(client_id)

    if not accepted:
        print(f"[REQUEST] Unlearning request from {client_id} was REJECTED by admin.")
        print("[UNLEARNING] No unlearning performed.")
        print("[DACM] No recovery triggered.")
        with _pending_lock:
            _pending_request = {}
        return

    with _pending_lock:
        _unlearning_running = True
        _pending_request = {}

    try:
        from unlearn_workflow import run_unlearn_workflow, SUFFIX

        print(f"[UNLEARNING] Target client: {client_id}")
        print("[UNLEARNING] Unlearning and verification workflow started")

        active_copy = set(_active_clients)
        success = run_unlearn_workflow(
            target_client=client_id,
            suffix=SUFFIX,
            active_clients=active_copy,
        )

        if success:
            _active_clients.discard(client_id)
            print(f"\n[SERVER] Active clients updated: {sorted(_active_clients)}")
        else:
            print(f"\n[SERVER] Workflow reported failure for {client_id}.")

    except Exception as exc:
        print(f"\n[ERROR] Unlearning workflow raised an exception: {exc}")
        import traceback
        traceback.print_exc()
    finally:
        with _pending_lock:
            _unlearning_running = False


# -----------------------------------------------------------------------
# HTTP Request Handler
# -----------------------------------------------------------------------

class UnlearningRequestHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):  # noqa: A002
        pass

    def do_POST(self):  # noqa: N802
        if self.path != "/request-unlearning":
            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})
            return

        content_length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(content_length) if content_length else b""

        try:
            body = json.loads(raw_body) if raw_body else {}
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON body."})
            return

        client_id = body.get("client_id", "").strip()
        request_type = body.get("request", "").strip()

        if request_type != "unlearn":
            self._send_json(400, {
                "error": f"Unknown request type '{request_type}'. Expected 'unlearn'."
            })
            return

        print(f"\n[REQUEST] Unlearning request received from {client_id}")

        with _pending_lock:
            ok, reason = _validate_request(client_id)
            if not ok:
                print(f"[VALIDATION] REJECTED — {reason}")
                self._send_json(409, {"status": "REJECTED", "reason": reason})
                return

            _pending_request["client_id"] = client_id

        print(f"[VALIDATION] Client {client_id} is active")
        print("[REQUEST] Status: PENDING")

        self._send_json(202, {
            "status": "PENDING",
            "client_id": client_id,
            "message": (
                "Request received and is pending admin approval. "
                "Check the server terminal."
            ),
        })

        t = threading.Thread(
            target=_handle_approved_or_rejected,
            args=(client_id,),
            daemon=True,
        )
        t.start()

    def do_GET(self):  # noqa: N802
        if self.path == "/status":
            self._send_json(200, {
                "server": "unlearn_server",
                "known_clients": sorted(KNOWN_CLIENTS),
                "active_clients": sorted(_active_clients),
                "pending_request": _pending_request or None,
                "unlearning_running": _unlearning_running,
            })
        else:
            self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload, indent=2).encode()
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    from unlearn_workflow import get_effective_unlearn_config

    eff_cfg = get_effective_unlearn_config()
    print("\n" + "=" * 60)
    print("  UNLEARNING REQUEST SERVER")
    print("=" * 60)
    print(f"  Env file        : {_LOADED_ENV_FILE or 'none (process env / defaults)'}")
    print(f"  Port            : {UNLEARN_PORT}")
    print(f"  Known clients   : {sorted(KNOWN_CLIENTS)}")
    print(f"  Active clients  : {sorted(_active_clients)}")
    print(f"  Suffix          : {eff_cfg['suffix']}")
    print(f"  Unlearn LR/Steps: {eff_cfg['unlearn_lr']} / {eff_cfg['unlearn_steps']}")
    print(f"  DACM Params     : tau_safe={eff_cfg['dacm_tau_safe']}, alpha={eff_cfg['dacm_alpha']}, "
          f"epochs={eff_cfg['dacm_recovery_epochs']}, lr={eff_cfg['dacm_recovery_lr']}, "
          f"wd={eff_cfg['dacm_weight_decay']}, opt={eff_cfg['dacm_recovery_optimizer']}")
    print(f"  DACM DP-SGD     : {eff_cfg['dacm_use_dp']} (USE_DP={eff_cfg['use_dp']})")
    print("  Admin approval  : terminal prompt [y/n]")
    print("=" * 60)
    print(f"\n[UNLEARN SERVER] Listening on http://0.0.0.0:{UNLEARN_PORT}")
    print("[UNLEARN SERVER] Waiting for unlearning requests...")
    print("[UNLEARN SERVER] Press Ctrl+C to stop.\n")

    httpd = HTTPServer(("0.0.0.0", UNLEARN_PORT), UnlearningRequestHandler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[UNLEARN SERVER] Shutting down.")
        httpd.server_close()
