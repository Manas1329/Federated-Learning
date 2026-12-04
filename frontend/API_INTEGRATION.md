# Frontend API integration map

The Vite development server proxies `/api` and `/ws` to the FastAPI server at
`http://127.0.0.1:8000`. Browser requests use the authenticated user's bearer
token. WebSocket connections obtain a short-lived ticket from
`POST /api/auth/ws-ticket`; the frontend does not send an agent token.

## Authentication

| Method and path | Purpose | Response used |
|---|---|---|
| `POST /api/auth/login` | Authenticate username/password | Access token, role, username, hospital ID/name and display name |
| `GET /api/auth/me` | Restore and validate the session | User profile and role |
| `POST /api/auth/logout` | Record logout | Success/message |
| `POST /api/auth/ws-ticket` | Issue short-lived, single-use socket ticket | Ticket and expiry seconds |

## Admin API

All admin paths below are under `/api/admin` and are protected by the backend's
admin role dependency.

| Path | Purpose and response |
|---|---|
| `GET /dashboard/stats` | Summary schema exists, but this endpoint currently supplies hard-coded fallback metrics when records are missing; the new overview deliberately does not consume it |
| `GET /hospitals` | Hospital records; does not include associated user records |
| `DELETE /hospitals/{id}` | Permanently removes a hospital, its hospital users, agents/sessions, participation links and hospital-specific training records; blocks active experiment participation or connected agent sessions and preserves detached audit history |
| `GET /hospitals/status` | Participation/trust status list; not used by the new dashboard because it includes a hard-coded update-quality estimate |
| `POST /hospitals` | Create hospital and initial user; accepts submitted account credentials and currently seeds synthetic hospital measurement fields that this UI does not display |
| `GET /agents` | Registered agent records and heartbeat data; does not return agent token material |
| `POST /agents/provision`, `POST /agents/{id}/revoke` | Provision an agent with a one-time plaintext token or revoke it; the token is held only in the provisioning page's transient component state and is not persisted |
| `GET /trust-distribution`, `PATCH /hospitals/{id}/trust-status` | Trust counts and trust classification/score update |
| `GET /fl/status`, `GET /processes`, `GET /processes/{id}` | Server/process state and recent logs |
| `POST /fl/init-model`, `POST /fl/start-round`, `POST /fl/stop-server` | Start/stop federated training processes; response contains success, message and optional process details |
| `GET /fl/global-metrics` | Metrics-reader object with rounds, accuracies, losses, latest values and run identifier; if the active run folder is missing, returns `status: "unavailable"`, an explanation, empty series, and `latest: null` |
| `GET /model-updates` | Database-backed received model-update records and their backend status |
| `GET /experiments/list`, `GET /workspace/ls`, `GET /workspace/view` | Experiment workspace file listing, scoped directory listing and supported result preview |
| `POST /experiments/orchestrate/start`, `POST /experiments/orchestrate/stop` | Start/stop a tracked run; start accepts selected hospital codes, rounds, target clients and server address and returns the launch status/delivery result |
| `GET /settings`, `POST /settings`, `POST /settings/reset` | Read/save/reset validated runtime settings, including run identity/mode, split ratios and seeds, rounds, local epochs, batch size, learning rate, early stopping, DP, quantization and execution timeouts; values are passed as environment overrides to supported future subprocess launches |
| `GET /audit-logs`, `GET /outputs/summary` | Audit events, model files, output roots and optional model-registry CSV rows |

## Hospital API

All hospital paths are under `/api/hospital`. The backend derives the hospital
from the authenticated user; frontend calls do not accept a hospital ID.

| Path | Purpose and response |
|---|---|
| `GET /profile` | Authenticated hospital identity, contact/account fields, current stored trust score/status and team members; the UI displays the signed-in user and hospital identity only |
| `GET /training/status`, `GET /training/metrics-curve`, `GET /processes` | Own backend-managed client process state, config, metrics-reader curve and process list; no synthetic legacy summary/performance endpoint is used |
| `GET /processes/{id}` | Process details/log tail; backend verifies the process belongs to the authenticated hospital |
| `POST /processes/{id}/stop` | Stop a process after backend ownership verification; the UI requires confirmation |
| `GET /activity` | Hospital-scoped audit activity, used for recent activity and available trust-related events |
| `GET /outputs/summary`, `GET /workspace/roots` | Hospital-scoped dataset/output summary and visible workspace roots; the configuration page uses dataset metadata only |
| `GET /unlearning/requests`, `POST /unlearning/request` | Hospital-scoped unlearning request records/actions; not part of this dashboard phase |

`GET /dashboard/stats` and `GET /training/performance` are not used: their
implementations substitute fixed or random values when records are missing.
`GET /privacy-overview` is also not used because some returned status values
are hard-coded rather than runtime-verified.

The backend has `POST /training/start-client` and `POST /training/stop-client`,
but these manage a backend-hosted legacy Flower client process, not the
separately deployed laptop agent. The hospital UI does not call either route
and does not start local Python processes from the browser. The agent is started
manually on the hospital laptop with `python -m deployment.agent.main`.
`POST /uploads` is an existing hospital-scoped upload route, but it is not
exposed in this UI; in particular, the models page never uploads X-ray images.

## WebSocket protocol

| Path | Purpose | Relevant messages |
|---|---|---|
| `/ws/admin` | Admin-scoped status/events | `welcome`, `process_history`, `process_log`, `process_status`, `metrics_update` |
| `/ws/hospital/{hospital_id}` | Authenticated hospital-scoped events | `welcome`, `process_history`, `process_log`, `process_status`, `metrics_update` |
| `/ws/process/{process_id}` | Scoped process history and live output | `process_history`, `process_log`, `process_status` |

The backend also exposes agent-only `POST /api/agent/register`,
`POST /api/agent/heartbeat`, `POST /api/agent/logs`, and
`/api/agent/ws/{hospital_code}`. These use agent credentials and are not called
from the browser. There is no hospital-user endpoint for reading registered
agent status, heartbeat timestamps or connection history, so the hospital UI
reports those fields as unavailable rather than inferring them from a different
process. Admin provisioning (`POST /api/admin/agents/provision`) returns a
one-time plaintext agent token; only an administrator can invoke it, and the
admin page displays that token once in transient page state without writing it
to browser storage.

The shared hospital terminal obtains a fresh ticket for each connection,
reconnects with capped exponential backoff, closes the socket on unmount, and
replaces stale per-process history when a reconnect sends a new snapshot.
Timestamped duplicate process events are ignored, and the page renders only
messages for the currently selected process.

## Backend capabilities not available in the frontend

- There is no `GET` endpoint for persisted `ExperimentRun` records, experiment configuration/status history, or active run progress. The history page therefore shows actual workspace artifacts, in-memory process records, launch responses while the page remains open, and global metrics without claiming they belong to a specific historical run.
- The tracked orchestrator route currently does not accept local epochs, batch size, differential privacy or quantization parameters. Its client defaults are 2 local epochs, batch size 32, DP disabled and quantization enabled. The separate `/fl/start-round` endpoint accepts rounds, client counts, DP and quantization but does not accept a hospital allow-list.
- The backend has no model checkpoint approval/rejection or promotion/deployment endpoint. The Model Studio shows file and update records/status only.
- Trust audit history contains descriptions and timestamps, but no historical score series or aggregation contribution details.
- Hospital records do not expose associated users through an admin list endpoint, and hospital editing is not supported. Hospital creation, deactivation/reactivation, and guarded permanent deletion are supported.
- `/system-status` currently returns hard-coded `true` values, so the admin overview does not present it as verified service health. It reports API availability based on real request outcomes instead.
- There is no hospital configuration-update endpoint; hospital settings shown
  in the frontend are read-only.
- There is no hospital-user agent registry/session/heartbeat read API. Agent
  connectivity cannot be inferred from backend-managed Flower process state.
- There is no hospital-facing persisted experiment-run or participation
  history endpoint. The history page combines actual hospital-scoped process,
  audit and metrics records without labeling them as complete experiment runs.
- There is no prediction/inference endpoint. The My Models & Prediction page
  explains the gap instead of presenting experimental checkpoints as approved
  models or generating predictions.
- There is no hospital-facing model registry, approval/version/evaluation
  endpoint or model-download endpoint.
- Hospital codes are passed to tracked-run orchestration as comma-separated
  text; the frontend prevents comma-containing codes from being selected or
  newly created for that workflow.
- Hospital training-history records have no non-synthetic round-history
  endpoint. The page uses recorded metrics and hospital-scoped activity/process
  history instead of the legacy endpoint that synthesizes missing round data.
- The hospital privacy overview includes descriptive/hard-coded values and is
  not consumed as proof of runtime differential-privacy or secure-communication
  state. The UI shows only the stored epsilon and quantization configuration
  fields available from the hospital profile/status responses.
- Hospital account preferences/password changes have no API endpoint.
- The privacy-overview route returns descriptive status fields; the frontend
  does not treat them as cryptographic or runtime attestations.
- Several older summary/performance endpoints generate fallback sample values
  when the database or metrics files are empty. The frontend charts use the
  metrics-reader endpoints and render an empty state when recorded measurements
  are absent; it does not use those fallback performance endpoints.

## Local development

From the repository root, start FastAPI and Vite in separate terminals:

```powershell
uvicorn webapp.main:app --reload
npm --prefix frontend run dev
```

Open `http://localhost:5173` for the new React application. FastAPI's `/` route
redirects to the Vite frontend by default; set `FRONTEND_URL` when the frontend
is hosted at a different origin. The existing Jinja routes remain available as
a fallback, but are not the default application entry point.

The Vite server runs on port `5173` and proxies API and WebSocket traffic to
FastAPI on port `8000`. Run the frontend checks with
`npm --prefix frontend test` and `npm --prefix frontend run build`.


.\venv\Scripts\python.exe -m uvicorn webapp.main:app --reload --host 127.0.0.1 --port 8000

npm --prefix frontend run dev