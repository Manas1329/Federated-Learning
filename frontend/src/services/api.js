const TOKEN_KEY = "fedmed_access_token";

export function getStoredToken() {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token) {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

function queryString(params = {}) {
  const search = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== "") {
      search.set(key, String(value));
    }
  });
  const value = search.toString();
  return value ? `?${value}` : "";
}

async function request(path, options = {}) {
  const token = getStoredToken();
  const headers = new Headers(options.headers || {});
  if (token) headers.set("Authorization", `Bearer ${token}`);

  const isFormData = options.body instanceof FormData;
  if (options.body && !isFormData && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  let response;
  try {
    response = await fetch(path, { ...options, headers });
  } catch (error) {
    throw new Error(`Could not reach the API: ${error.message}`);
  }

  if (response.status === 401) {
    setStoredToken(null);
    window.dispatchEvent(new Event("auth:unauthorized"));
  }

  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    const detail = payload && typeof payload === "object" ? payload.detail : payload;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return payload;
}

const get = (path, params) => request(`${path}${queryString(params)}`);
const post = (path, body = {}) =>
  request(path, { method: "POST", body: JSON.stringify(body) });

export const api = {
  login: (username, password) => post("/api/auth/login", { username, password }),
  logout: () => post("/api/auth/logout"),
  me: () => get("/api/auth/me"),
  issueWsTicket: () => post("/api/auth/ws-ticket"),

  adminStats: () => get("/api/admin/dashboard/stats"),
  adminHospitals: () => get("/api/admin/hospitals"),
  adminHospitalStatus: () => get("/api/admin/hospitals/status"),
  createHospital: (payload) => post("/api/admin/hospitals", payload),
  deleteHospital: (id) => request(`/api/admin/hospitals/${id}`, { method: "DELETE" }),
  updateHospitalTrust: (id, trust_status, trust_score) =>
    request(`/api/admin/hospitals/${id}/trust-status${queryString({ trust_status, trust_score })}`, {
      method: "PATCH",
    }),
  adminAgents: () => get("/api/admin/agents"),
  provisionAgent: (hospitalId, agentName) =>
    request(`/api/admin/agents/provision${queryString({ hospital_id: hospitalId, agent_name: agentName })}`, {
      method: "POST",
    }),
  revokeAgent: (agentId) =>
    request(`/api/admin/agents/${encodeURIComponent(agentId)}/revoke`, { method: "POST" }),
  adminTrustDistribution: () => get("/api/admin/trust-distribution"),
  adminSystemStatus: () => get("/api/admin/system-status"),
  adminGlobalMetrics: (suffix) => get("/api/admin/fl/global-metrics", { suffix }),
  adminModelUpdates: (limit = 50) => get("/api/admin/model-updates", { limit }),
  adminProcesses: (process_type) => get("/api/admin/processes", { process_type }),
  adminProcess: (id, tail = 200) => get(`/api/admin/processes/${encodeURIComponent(id)}`, { tail }),
  stopAdminProcess: (id) => post(`/api/admin/processes/${encodeURIComponent(id)}/stop`),
  initializeModel: () => post("/api/admin/fl/init-model"),
  startFederatedRound: (payload) => post("/api/admin/fl/start-round", payload),
  stopFederatedServer: () => post("/api/admin/fl/stop-server"),
  adminFlStatus: () => get("/api/admin/fl/status"),
  adminExperiments: () => get("/api/admin/experiments/list"),
  runExperiment: (payload) => post("/api/admin/experiments/run", payload),
  orchestrateExperiment: (params) => request(`/api/admin/experiments/orchestrate/start${queryString(params)}`, { method: "POST" }),
  stopExperiment: (run_id) => request(`/api/admin/experiments/orchestrate/stop${queryString({ run_id })}`, { method: "POST" }),
  adminSettings: () => get("/api/admin/settings"),
  saveAdminSettings: (values) => post("/api/admin/settings", { values }),
  resetAdminSettings: () => post("/api/admin/settings/reset"),
  adminAuditLogs: (params = {}) => get("/api/admin/audit-logs", params),
  adminOutputs: () => get("/api/admin/outputs/summary"),
  adminProcessRegistry: () => get("/api/admin/process-registry"),
  adminWorkspaceView: (rootKey, relPath) =>
    get("/api/admin/workspace/view", { root_key: rootKey, rel_path: relPath }),

  hospitalProfile: () => get("/api/hospital/profile"),
  hospitalTrainingStatus: () => get("/api/hospital/training/status"),
  hospitalMetrics: (suffix) => get("/api/hospital/training/metrics-curve", { suffix }),
  hospitalProcesses: () => get("/api/hospital/processes"),
  hospitalProcess: (id, tail = 200) => get(`/api/hospital/processes/${encodeURIComponent(id)}`, { tail }),
  stopHospitalProcess: (id) => post(`/api/hospital/processes/${encodeURIComponent(id)}/stop`),
  hospitalActivity: (limit = 50) => get("/api/hospital/activity", { limit }),
  hospitalUnlearningRequests: () => get("/api/hospital/unlearning/requests"),
  createUnlearningRequest: (payload) => post("/api/hospital/unlearning/request", payload),
  hospitalOutputs: () => get("/api/hospital/outputs/summary"),
  hospitalWorkspaceRoots: () => get("/api/hospital/workspace/roots"),
};

export function getWebSocketUrl(path, ticket) {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${protocol}//${window.location.host}${path}${queryString({ ticket })}`;
}
