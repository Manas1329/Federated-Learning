import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, Building2, Clipboard, Cpu, RefreshCw, ShieldCheck, Trash2, Users, Wifi,
} from "lucide-react";
import { Link } from "react-router-dom";
import { useAuth } from "../context/AuthContext";
import { api } from "../services/api";
import { useAction } from "../hooks/useAction";
import { useApiData } from "../hooks/useApiData";
import { useLiveSocket } from "../hooks/useLiveSocket";
import {
  ActionButton, DataState, DataTable, EmptyState, Feedback, FormField, LineChart,
  MetricCard, Notice, PageHeader, Panel, StatusBadge, formatDate, formatNumber,
} from "../components/ui";
import {
  getModelReviewStatus, isSensitiveSetting, readParticipantCodes,
  validateAdminSettings, writeParticipantCodes,
} from "./adminUtils";

function usePeriodicRefresh(refresh, interval = 15000) {
  useEffect(() => {
    const timer = window.setInterval(refresh, interval);
    return () => window.clearInterval(timer);
  }, [refresh, interval]);
}

function metricsToRows(curve) {
  if (!curve || !Array.isArray(curve.rounds)) return [];
  return curve.rounds.map((round, index) => ({
    round,
    accuracy: curve.accuracies?.[index],
    loss: curve.losses?.[index],
  })).filter((row) => row.accuracy !== null && row.accuracy !== undefined);
}

async function loadAdminSources(sources) {
  const entries = Object.entries(sources);
  const results = await Promise.allSettled(entries.map(([, load]) => load()));
  return Object.fromEntries(entries.map(([name], index) => {
    const result = results[index];
    return [name, result.status === "fulfilled"
      ? { data: result.value }
      : { error: result.reason?.message || "The endpoint could not be loaded." }];
  }));
}

function sourceData(sources, name, fallback) {
  return sources?.[name]?.data ?? fallback;
}

function SourceErrors({ sources, labels }) {
  return Object.entries(sources || {}).filter(([, result]) => result.error).map(([name, result]) => (
    <Notice key={name} tone="warning">{labels[name] || name}: {result.error}</Notice>
  ));
}

function isConnectedAgent(agent) {
  return ["online", "idle", "training", "connected"].includes(String(agent.status || "").toLowerCase());
}

function latestHeartbeat(agents) {
  return agents.reduce((latest, agent) => {
    if (!agent.last_heartbeat) return latest;
    return !latest || new Date(agent.last_heartbeat) > new Date(latest)
      ? agent.last_heartbeat
      : latest;
  }, null);
}

export function AdminOverviewPage() {
  const { data, loading, error, refresh } = useApiData(() => loadAdminSources({
    hospitals: api.adminHospitals,
    agents: api.adminAgents,
    processes: api.adminProcesses,
    activity: () => api.adminAuditLogs({ limit: 30 }),
    metrics: api.adminGlobalMetrics,
    server: api.adminFlStatus,
  }));
  usePeriodicRefresh(refresh);
  const hospitals = sourceData(data, "hospitals", []);
  const agents = sourceData(data, "agents", []);
  const processes = sourceData(data, "processes", { processes: [] }).processes || [];
  const activity = sourceData(data, "activity", []);
  const metrics = sourceData(data, "metrics", null);
  const server = sourceData(data, "server", null);
  const chartRows = useMemo(() => metricsToRows(metrics), [metrics]);
  const activeProcesses = processes.filter((process) => ["running", "starting"].includes(String(process.status).toLowerCase()));
  const onlineAgents = agents.filter(isConnectedAgent);
  const hospitalRows = hospitals.map((hospital) => {
    const hospitalAgents = agents.filter((agent) => agent.hospital_id === hospital.id);
    return {
      ...hospital,
      agent_count: hospitalAgents.length,
      online_agents: hospitalAgents.filter(isConnectedAgent).length,
      latest_heartbeat: latestHeartbeat(hospitalAgents),
    };
  });
  const trainingActivity = activity.filter((item) => /training|model aggregation/i.test(item.event_type || ""));
  const hasSourceError = Object.values(data || {}).some((item) => item.error);

  return (
    <>
      <PageHeader eyebrow="Federated network" title="Network overview" description="Operational status and measurements reported by the platform APIs." actions={<button className="button button-outline" onClick={refresh}><RefreshCw size={15} /> Refresh</button>} />
      <DataState loading={loading} error={error} refresh={refresh}>
        <SourceErrors sources={data} labels={{
          hospitals: "Hospital records",
          agents: "Agent connections",
          processes: "Process state",
          activity: "Training activity",
          metrics: "Recorded training metrics",
          server: "Federated server",
        }} />
        <div className="metric-grid">
          <MetricCard label="Registered hospitals" value={hospitals.length} icon={Building2} />
          <MetricCard label="Active agents" value={onlineAgents.length} note="Agents reporting idle or training status" icon={Users} tone="green" />
          <MetricCard label="Active managed processes" value={activeProcesses.length} icon={Activity} tone="violet" />
          <MetricCard label="Last recorded round" value={metrics?.latest?.round ?? "—"} note={metrics?.status === "unavailable" ? "Results unavailable" : "Recorded metrics only"} icon={ShieldCheck} tone="teal" />
        </div>
        <div className="content-grid content-grid-wide">
          <Panel title="Global training measurements" description="Loaded from the metrics reader; only recorded rounds are plotted.">
            {metrics?.status === "unavailable" && <Notice tone="warning">{metrics.message}</Notice>}
            <LineChart data={chartRows} series={[
              { key: "accuracy", label: "Accuracy", color: "#0f8b8d" },
            ]} />
          </Panel>
          <Panel title="System and active experiment state" description="Availability is based on successful authenticated API requests; process records are backend-managed.">
            <div className="compact-row"><span>Admin API requests</span><StatusBadge value={hasSourceError ? "Partial response" : "Connected"} /></div>
            <div className="compact-row"><span>Federated server</span><StatusBadge value={server?.server_running ? "Running" : server ? "Stopped" : "Unavailable"} /></div>
            <div className="compact-row"><span>Active metrics variant</span><strong>{server?.active_suffix || "—"}</strong></div>
            <div className="compact-list">
              {activeProcesses.slice(0, 5).map((process) => (
                <div className="compact-row" key={process.process_id}>
                  <span>{process.process_type || "Process"} · {process.process_id}</span>
                  <StatusBadge value={process.status} />
                </div>
              ))}
              {!activeProcesses.length && <EmptyState title="No active managed processes" />}
            </div>
            <Notice tone="info">The backend does not expose a list of persisted orchestrated experiment runs or their current-round state. Active process records are shown instead.</Notice>
          </Panel>
        </div>
        <Panel title="Hospital and agent connections" description="Connection counts and heartbeat timestamps come from registered client-agent records.">
          <DataTable rows={hospitalRows} sortable pageSize={10} columns={[
            { key: "name", label: "Hospital" },
            { key: "code", label: "Code" },
            { key: "location", label: "Location" },
            { key: "is_active", label: "Account", render: (value) => <StatusBadge value={value ? "Active" : "Inactive"} /> },
            { key: "agent_count", label: "Registered agents" },
            { key: "online_agents", label: "Connected agents" },
            { key: "latest_heartbeat", label: "Latest heartbeat", render: (value) => formatDate(value) },
          ]} emptyTitle="No hospitals registered" />
        </Panel>
        <Panel title="Recent training activity" description="Training and model-aggregation audit events returned by the admin audit endpoint.">
          <DataTable rows={trainingActivity} sortable pageSize={8} columns={[
            { key: "timestamp", label: "Time", render: (value) => formatDate(value) },
            { key: "event_type", label: "Event" },
            { key: "description", label: "Details" },
            { key: "hospital_name", label: "Hospital" },
            { key: "status", label: "Result", render: (value) => <StatusBadge value={value} /> },
          ]} emptyTitle="No training activity recorded" />
        </Panel>
      </DataState>
    </>
  );
}

export function AdminLobbyPage() {
  const { data, loading, error, refresh } = useApiData(() => Promise.all([
    api.adminHospitals(), api.adminAgents(),
  ]).then(([hospitals, agents]) => ({ hospitals, agents })));
  usePeriodicRefresh(refresh);
  const action = useAction();
  const [query, setQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState("all");
  const [hospitalId, setHospitalId] = useState("");
  const [agentName, setAgentName] = useState("");
  const [provisionedToken, setProvisionedToken] = useState(null);
  const [provisionError, setProvisionError] = useState("");
  const [copyError, setCopyError] = useState("");
  const hospitals = data?.hospitals || [];
  const activeHospitals = hospitals.filter((hospital) => hospital.is_active);
  const hospitalNames = new Map(hospitals.map((hospital) => [hospital.id, hospital.name]));
  const agents = (data?.agents || []).map((agent) => ({
    ...agent,
    hospital_name: hospitalNames.get(agent.hospital_id) || `Hospital ${agent.hospital_id}`,
  }));
  const filteredAgents = agents.filter((agent) => {
    const matchesText = `${agent.agent_name} ${agent.hospital_name} ${agent.status}`.toLowerCase().includes(query.toLowerCase());
    const matchesStatus = statusFilter === "all" || String(agent.status).toLowerCase() === statusFilter;
    return matchesText && matchesStatus;
  });
  const provision = async (event) => {
    event.preventDefault();
    const hospital = hospitals.find((item) => String(item.id) === hospitalId);
    if (!hospital?.is_active) {
      setProvisionError("Select an active hospital before provisioning an agent.");
      return;
    }
    if (!agentName.trim() || agentName.trim().length > 100) {
      setProvisionError("Agent name must contain between 1 and 100 non-whitespace characters.");
      return;
    }
    setProvisionError("");
    const result = await action.run(
      () => api.provisionAgent(hospital.id, agentName.trim()),
      "Agent provisioned. Copy its token now; it cannot be retrieved again.",
    );
    if (result) {
      if (!result.plaintext_token) {
        setProvisionError("The backend created this agent but did not return its one-time token. Revoke this agent and provision a replacement.");
        refresh();
        return;
      }
      setProvisionedToken({
        plaintext: result.plaintext_token,
        agentName: result.agent_name,
        hospitalName: hospital.name,
        note: result.note,
      });
      setAgentName("");
      refresh();
    }
  };
  const revoke = async (agent) => {
    if (!window.confirm(`Revoke agent "${agent.agent_name}" for ${agent.hospital_name}? This cannot be undone.`)) return;
    const result = await action.run(() => api.revokeAgent(agent.id), `Agent ${agent.agent_name} revoked.`);
    if (result) refresh();
  };
  const copyProvisionedToken = async () => {
    try {
      await navigator.clipboard.writeText(provisionedToken.plaintext);
      setCopyError("");
    } catch (reason) {
      setCopyError(reason.message || "Clipboard access failed. Select and copy the token manually.");
    }
  };

  return (
    <>
      <PageHeader eyebrow="Clients" title="Hospital client lobby" description="Review hospital participation and registered client-agent connectivity." />
      <DataState loading={loading} error={error} refresh={refresh}>
        <div className="metric-grid metric-grid-three">
          <MetricCard label="Hospitals" value={hospitals.length} icon={Building2} />
          <MetricCard label="Registered agents" value={agents.length} icon={Cpu} tone="violet" />
          <MetricCard label="Active agents" value={agents.filter(isConnectedAgent).length} note="Agents reporting idle or training status" icon={Wifi} tone="green" />
        </div>
        <SourceErrors sources={{ actions: { error: action.error || provisionError } }} labels={{ actions: "Agent action" }} />
        {action.message && !provisionError && <Notice tone="success">{action.message}</Notice>}
        <div className="content-grid content-grid-wide">
          <Panel title="Provision a client agent" description="The agent will be associated with the selected hospital. Its generated token is shown only in the one-time confirmation below.">
            <form onSubmit={provision}>
              <div className="settings-grid settings-grid-compact">
                <FormField label="Hospital">
                  <select required value={hospitalId} onChange={(event) => setHospitalId(event.target.value)}>
                    <option value="">Select a hospital</option>
                    {activeHospitals.map((hospital) => (
                      <option key={hospital.id} value={hospital.id}>{hospital.name} ({hospital.code})</option>
                    ))}
                  </select>
                </FormField>
                <FormField label="Agent name" hint="1–100 characters">
                  <input required minLength="1" maxLength="100" value={agentName} onChange={(event) => setAgentName(event.target.value)} />
                </FormField>
              </div>
              <div className="form-actions"><ActionButton busy={action.busy} type="submit" disabled={!activeHospitals.length}>Provision agent</ActionButton></div>
            </form>
          </Panel>
          <Panel title="Hospital records" description="Account and last-seen data returned by the hospital API.">
            <DataTable rows={hospitals} sortable pageSize={8} columns={[
              { key: "name", label: "Hospital" },
              { key: "code", label: "Code" },
              { key: "location", label: "Location" },
              { key: "is_active", label: "Account", render: (value) => <StatusBadge value={value ? "Active" : "Inactive"} /> },
              { key: "last_seen", label: "Last seen", render: (value) => formatDate(value) },
            ]} />
          </Panel>
        </div>
        <Panel
          title="Registered agents"
          description="Provisioning stores only a token hash. Last heartbeat and status are returned by the backend."
          action={<div className="table-filters">
            <input aria-label="Search agents" placeholder="Search agents or hospitals" value={query} onChange={(event) => setQuery(event.target.value)} />
            <select aria-label="Filter agents by status" value={statusFilter} onChange={(event) => setStatusFilter(event.target.value)}>
              <option value="all">All statuses</option>
              {["online", "idle", "training", "offline", "error", "revoked"].map((status) => <option key={status} value={status}>{status}</option>)}
            </select>
          </div>}
        >
          <DataTable rows={filteredAgents} sortable pageSize={10} columns={[
            { key: "agent_name", label: "Agent" },
            { key: "hospital_name", label: "Hospital" },
            { key: "status", label: "Connection", render: (value) => <StatusBadge value={value} /> },
            { key: "dataset_version", label: "Dataset version" },
            { key: "tailscale_ip", label: "Network address" },
            { key: "last_heartbeat", label: "Last heartbeat", render: (value) => formatDate(value) },
            { key: "revoked_at", label: "Revoked", render: (value) => formatDate(value) },
            { key: "id", label: "Action", sortable: false, render: (_, agent) => agent.revoked_at || String(agent.status).toLowerCase() === "revoked"
              ? <StatusBadge value="Revoked" />
              : <button className="button button-small button-danger" disabled={action.busy} onClick={() => revoke(agent)}>Revoke</button> },
          ]} emptyTitle={agents.length ? "No agents match these filters" : "No client agents registered"} />
        </Panel>
      </DataState>
      {provisionedToken && (
        <div className="token-backdrop">
          <section className="token-dialog" role="dialog" aria-modal="true" aria-labelledby="token-dialog-title">
            <div className="eyebrow">One-time credential</div>
            <h2 id="token-dialog-title">Agent token for {provisionedToken.agentName}</h2>
            <p>{provisionedToken.note || "This token will not be shown again."} Copy it now and transfer it through your approved secure channel to {provisionedToken.hospitalName}.</p>
            <Notice tone="warning">Do not close this dialog until you have securely stored the token. Closing clears it from this page permanently.</Notice>
            <FormField label="Plaintext agent token">
              <input className="secret-value" readOnly value={provisionedToken.plaintext} onFocus={(event) => event.target.select()} />
            </FormField>
            {copyError && <Notice tone="error">{copyError}</Notice>}
            <div className="form-actions">
              <ActionButton variant="outline" onClick={copyProvisionedToken}><Clipboard size={14} /> Copy token</ActionButton>
              <ActionButton onClick={() => { setProvisionedToken(null); setCopyError(""); }}>I have stored the token</ActionButton>
            </div>
          </section>
        </div>
      )}
    </>
  );
}

const SETTING_LABELS = {
  TRAINING_MODE: "Training mode",
  INIT_MODEL_PATH: "Initial model checkpoint path",
  RUN_ID: "Run ID",
  EXPERIMENT_SEED: "Experiment seed",
  SPLIT_SEED: "Dataset split seed",
  TRAIN_RATIO: "Training data ratio",
  VALIDATION_RATIO: "Validation data ratio",
  TEST_RATIO: "Test data ratio",
  USE_QUANTIZATION: "Enable model quantization",
  USE_DP: "Enable differential privacy",
  DP_EPSILON: "Differential privacy epsilon",
  NUM_ROUNDS: "Federated rounds",
  MIN_ROUNDS: "Minimum federated rounds",
  LOCAL_EPOCHS: "Local epochs",
  BATCH_SIZE: "Batch size",
  LEARNING_RATE: "Learning rate",
  FORCE_CPU: "Force CPU",
  FL_SERVER_ADDRESS: "Flower server address",
  TARGET_CLIENTS: "Target clients",
  MIN_CLIENTS: "Minimum clients",
  EXPERIMENT_TIMEOUT_SEC: "Experiment timeout (seconds)",
  EARLY_STOPPING_ENABLED: "Enable early stopping",
  EARLY_STOPPING_PATIENCE: "Early stopping patience",
  EARLY_STOPPING_MIN_DELTA: "Early stopping minimum delta",
  DP_NOISE_MULTIPLIER: "DP noise multiplier",
  DP_MAX_GRAD_NORM: "DP maximum gradient norm",
  DP_DELTA: "DP delta",
  DP_ACCOUNTANT: "DP accountant",
  ADAPTIVE_DROPOUT_ENABLED: "Adaptive dropout",
  FIXED_DEADLINE_CONTROL: "Fixed deadline control",
  DROPOUT_HARD_DEADLINE: "Dropout hard deadline (seconds)",
  ROUND_TIMEOUT: "Round timeout (seconds)",
};

const SETTING_LIMITS = {
  NUM_ROUNDS: { min: 1, max: 500, step: 1 },
  MIN_ROUNDS: { min: 1, max: 500, step: 1 },
  LOCAL_EPOCHS: { min: 1, max: 50, step: 1 },
  BATCH_SIZE: { min: 1, max: 256, step: 1 },
  EXPERIMENT_SEED: { min: 0, max: 4294967295, step: 1 },
  SPLIT_SEED: { min: 0, max: 4294967295, step: 1 },
  TRAIN_RATIO: { min: 0, max: 1, step: "any" },
  VALIDATION_RATIO: { min: 0, max: 1, step: "any" },
  TEST_RATIO: { min: 0, max: 1, step: "any" },
  TARGET_CLIENTS: { min: 1, max: 50, step: 1 },
  MIN_CLIENTS: { min: 1, max: 50, step: 1 },
  LEARNING_RATE: { min: 0, max: 1, step: "any" },
  EARLY_STOPPING_PATIENCE: { min: 1, max: 500, step: 1 },
  EARLY_STOPPING_MIN_DELTA: { min: 0, step: "any" },
  DP_NOISE_MULTIPLIER: { min: 0, max: 10, step: "any" },
  DP_MAX_GRAD_NORM: { min: 0, max: 20, step: "any" },
  DP_DELTA: { min: 0, max: 1, step: "any" },
  DP_EPSILON: { min: 0, step: "any" },
  EXPERIMENT_TIMEOUT_SEC: { min: 60, max: 7200, step: 1 },
  DROPOUT_HARD_DEADLINE: { min: 1, step: 1 },
  ROUND_TIMEOUT: { min: 1, step: 1 },
};

const SETTING_CHOICES = {
  TRAINING_MODE: ["warm_start", "fresh"],
  DP_ACCOUNTANT: ["prv", "rdp"],
};

export function AdminTrainingConfigPage() {
  const { data, loading, error, refresh } = useApiData(async () => {
    const [settings, hospitals] = await Promise.all([api.adminSettings(), api.adminHospitals()]);
    return { settings, hospitals };
  });
  const action = useAction();
  const [draft, setDraft] = useState({});
  const [validationError, setValidationError] = useState("");
  const [selectedCodes, setSelectedCodes] = useState(() => readParticipantCodes());
  useEffect(() => {
    if (data?.settings?.settings) {
      setDraft(Object.fromEntries(
        Object.entries(data.settings.settings)
          .filter(([key]) => !isSensitiveSetting(key))
          .map(([key, item]) => [key, item.value]),
      ));
    }
  }, [data?.settings?.settings]);
  useEffect(() => {
    if (!data?.hospitals) return;
    const allowedCodes = new Set(data.hospitals
      .filter((hospital) => hospital.is_active && !hospital.code.includes(","))
      .map((hospital) => hospital.code));
    setSelectedCodes((current) => current.filter((code) => allowedCodes.has(code)));
  }, [data?.hospitals]);
  useEffect(() => {
    writeParticipantCodes(selectedCodes);
  }, [selectedCodes]);
  const save = async (event) => {
    event.preventDefault();
    const invalid = validateAdminSettings(draft);
    if (invalid) {
      setValidationError(invalid);
      return;
    }
    setValidationError("");
    const result = await action.run(() => api.saveAdminSettings(draft), "Configuration saved. It will apply to supported future subprocesses.");
    if (result) refresh();
  };
  const reset = async () => {
    if (!window.confirm("Reset runtime overrides to backend defaults?")) return;
    const result = await action.run(api.resetAdminSettings, "Runtime settings reset to defaults.");
    if (result) {
      setValidationError("");
      refresh();
    }
  };
  const toggleHospital = (code, checked) => {
    setSelectedCodes((current) => {
      const next = checked ? [...current, code] : current.filter((item) => item !== code);
      return next;
    });
  };
  const settings = data?.settings?.settings || {};
  const hospitals = (data?.hospitals || []).filter((hospital) => hospital.is_active);

  return (
    <>
      <PageHeader eyebrow="Operations" title="Training configuration" description="Configure federated training, data splits, early stopping, privacy, and execution limits for future subprocesses." />
      <DataState loading={loading} error={error} refresh={refresh}>
        <Panel title="Federated learning settings" description="Values are validated in the browser and by the backend. Saved values apply to supported future subprocess launches." action={<button className="button button-outline" onClick={reset} disabled={action.busy}>Reset defaults</button>}>
          <form onSubmit={save}>
            <div className="settings-grid">
              {Object.entries(settings).filter(([key]) => !isSensitiveSetting(key)).map(([key, item]) => {
                const value = draft[key] ?? item.value;
                const isBoolean = typeof item.value === "boolean";
                const choices = SETTING_CHOICES[key];
                const limits = SETTING_LIMITS[key] || {};
                return (
                  <FormField key={key} label={SETTING_LABELS[key] || key} hint={`Current source: ${item.origin}`}>
                    {isBoolean ? (
                      <span className="toggle-field">
                        <input type="checkbox" checked={Boolean(value)} onChange={(event) => setDraft((current) => ({ ...current, [key]: event.target.checked }))} />
                        <span>{value ? "Enabled" : "Disabled"}</span>
                      </span>
                    ) : choices ? (
                      <select value={value} onChange={(event) => setDraft((current) => ({ ...current, [key]: event.target.value }))}>
                        {choices.map((choice) => <option key={choice} value={choice}>{choice}</option>)}
                      </select>
                    ) : (
                      <input
                        type={typeof item.value === "number" ? "number" : "text"}
                        min={limits.min}
                        max={limits.max}
                        step={limits.step || (typeof item.value === "number" && !Number.isInteger(item.value) ? "0.1" : "1")}
                        value={value}
                        onChange={(event) => setDraft((current) => ({
                          ...current,
                          [key]: typeof item.value === "number"
                            ? event.target.value === "" ? "" : Number(event.target.value)
                            : event.target.value,
                        }))}
                      />
                    )}
                  </FormField>
                );
              })}
            </div>
            {validationError && <Notice tone="error">{validationError}</Notice>}
            <div className="form-actions"><Feedback error={action.error} message={action.message} /><ActionButton busy={action.busy} type="submit">Save configuration</ActionButton></div>
          </form>
        </Panel>
        <Panel title="Participating hospitals" description="This selection stays in this browser session and is used only by tracked experiment launch. The standard federated server API does not accept a hospital allow-list.">
          {hospitals.length ? (
            <div className="participant-grid">
              {hospitals.map((hospital) => (
                <label className="participant-option" key={hospital.id}>
                  <input
                    type="checkbox"
                    checked={selectedCodes.includes(hospital.code)}
                    disabled={hospital.code.includes(",")}
                    onChange={(event) => toggleHospital(hospital.code, event.target.checked)}
                  />
                  <span><strong>{hospital.name}</strong><small>{hospital.code}</small></span>
                  <StatusBadge value={hospital.code.includes(",") ? "Unsupported code" : "Active account"} />
                </label>
              ))}
            </div>
          ) : <EmptyState title="No active hospitals available" detail="Register or activate a hospital before selecting it for an experiment." />}
          {hospitals.some((hospital) => hospital.is_active && hospital.code.includes(",")) && (
            <Notice tone="warning">Hospital codes containing commas cannot be selected because the tracked-run API accepts participants as a comma-separated value.</Notice>
          )}
          <div className="form-actions">
            <span className="muted-copy">{selectedCodes.length} participant(s) selected for the next tracked run.</span>
            <Link className="button button-outline" to="/admin/experiments">Review and launch tracked experiment</Link>
          </div>
        </Panel>
        <Notice tone="info">The standard federated server start API supports rounds, client counts, differential privacy and quantization. The tracked orchestrator accepts selected hospital codes but currently uses fixed client defaults; local epochs and batch size are not exposed by the admin settings or launch routes.</Notice>
      </DataState>
    </>
  );
}

export function AdminTrainingTerminalPage() {
  const { data, loading, error, refresh } = useApiData(async () => {
    const [status, processData, settings, agents, metrics] = await Promise.all([
      api.adminFlStatus(), api.adminProcesses(), api.adminSettings(),
      api.adminAgents(), api.adminGlobalMetrics(),
    ]);
    return { status, processes: processData.processes || [], settings, agents, metrics };
  });
  usePeriodicRefresh(refresh, 8000);
  const [targetClients, setTargetClients] = useState(2);
  const [minClients, setMinClients] = useState(2);
  const [numRounds, setNumRounds] = useState(1);
  const [useDp, setUseDp] = useState(false);
  const [quantization, setQuantization] = useState(false);
  const action = useAction();
  const [validationError, setValidationError] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const socket = useLiveSocket(selectedId ? `/ws/process/${encodeURIComponent(selectedId)}` : "", Boolean(selectedId));
  const initializedConfig = useRef(false);
  useEffect(() => {
    if (data?.settings?.settings && !initializedConfig.current) {
      const settings = data.settings.settings;
      setUseDp(Boolean(settings.USE_DP?.value));
      setQuantization(Boolean(settings.USE_QUANTIZATION?.value));
      setTargetClients(Number(settings.TARGET_CLIENTS?.value || 2));
      setMinClients(Number(settings.MIN_CLIENTS?.value || 2));
      setNumRounds(Number(settings.NUM_ROUNDS?.value || 1));
      initializedConfig.current = true;
    }
  }, [data?.settings?.settings]);
  useEffect(() => {
    if (selectedId) return;
    const runningServer = (data?.processes || []).find((process) => (
      process.process_type === "fl_server" && ["running", "starting"].includes(String(process.status).toLowerCase())
    ));
    if (runningServer) setSelectedId(runningServer.process_id);
  }, [data?.processes, selectedId]);
  const activeProcess = (data?.processes || []).find((process) => process.process_id === selectedId);
  const serverRunning = data?.status?.server_running;
  const connectedAgents = (data?.agents || []).filter(isConnectedAgent);
  const lastRecordedRound = data?.metrics?.latest?.round
    ?? metricsToRows(data?.metrics).at(-1)?.round
    ?? null;
  const logLines = socket.messages.flatMap((message) => {
    if (message.type === "process_history" && message.process_id === selectedId) return message.logs || [];
    if (message.type === "process_log" && message.process_id === selectedId) return [message.line];
    if (message.type === "process_status" && message.process_id === selectedId) return [`Process status: ${message.status}`];
    return [];
  });
  const start = async () => {
    const target = Number(targetClients);
    const minimum = Number(minClients);
    const rounds = Number(numRounds);
    if (!Number.isInteger(target) || target < 2 || target > 50
      || !Number.isInteger(minimum) || minimum < 2 || minimum > target
      || !Number.isInteger(rounds) || rounds < 1 || rounds > 500) {
      setValidationError("Use 2–50 target clients, a minimum from 2 through the target, and 1–500 rounds.");
      return;
    }
    setValidationError("");
    if (!window.confirm(`Start the federated server for ${rounds} rounds with ${minimum}–${target} clients?`)) return;
    const result = await action.run(() => api.startFederatedRound({
      target_clients: target, min_clients: minimum, num_rounds: rounds,
      use_dp: useDp, use_quantization: quantization,
    }), "Federated server start requested.");
    if (result) {
      if (result.process_id) setSelectedId(result.process_id);
      refresh();
    }
  };
  const stop = async () => {
    if (!window.confirm("Stop all running federated server processes?")) return;
    const result = await action.run(api.stopFederatedServer, "Stop request completed.");
    if (result) refresh();
  };
  return (
    <>
      <PageHeader eyebrow="Operations" title="Live training terminal" description="Monitor backend-managed server processes and their ticket-authenticated log stream." actions={<StatusBadge value={socket.status} />} />
      <DataState loading={loading} error={error} refresh={refresh}>
        {data?.metrics?.status === "unavailable" && <Notice tone="warning">{data.metrics.message}</Notice>}
        <div className="content-grid terminal-grid">
          <Panel title="Federated server status" description={data?.status?.active_suffix ? `Metrics run: ${data.status.active_suffix}` : "Server and process state from the backend."}>
            <div className="process-summary">
              <span className={`connection-orb ${serverRunning ? "is-live" : ""}`} />
              <div><strong>{serverRunning ? "Server running" : "Server stopped"}</strong><small>{(data?.status?.servers || []).length} server process record(s)</small></div>
            </div>
            <div className="service-grid terminal-summary-grid">
              <div className="service-row"><span>Last recorded round</span><strong>{lastRecordedRound ?? "—"}</strong></div>
              <div className="service-row"><span>Connected client agents</span><strong>{connectedAgents.length}</strong></div>
            </div>
            <div className="form-actions">
              <ActionButton busy={action.busy} onClick={start} disabled={Boolean(serverRunning)}>Start federated round</ActionButton>
              <ActionButton busy={action.busy} variant="danger" onClick={stop} disabled={!serverRunning}>Stop server</ActionButton>
            </div>
            {validationError && <Notice tone="error">{validationError}</Notice>}
            <Feedback error={action.error} message={action.message} />
            <div className="settings-grid settings-grid-compact">
              <FormField label="Target clients"><input type="number" min="2" max="50" step="1" value={targetClients} onChange={(event) => setTargetClients(event.target.value)} /></FormField>
              <FormField label="Minimum clients"><input type="number" min="2" max="50" step="1" value={minClients} onChange={(event) => setMinClients(event.target.value)} /></FormField>
              <FormField label="Rounds"><input type="number" min="1" max="500" step="1" value={numRounds} onChange={(event) => setNumRounds(event.target.value)} /></FormField>
              <FormField label="Differential privacy"><span className="toggle-field"><input type="checkbox" checked={useDp} onChange={(event) => setUseDp(event.target.checked)} /><span>{useDp ? "Enabled" : "Disabled"}</span></span></FormField>
              <FormField label="Quantization"><span className="toggle-field"><input type="checkbox" checked={quantization} onChange={(event) => setQuantization(event.target.checked)} /><span>{quantization ? "Enabled" : "Disabled"}</span></span></FormField>
            </div>
            <Notice tone="info">This server-start endpoint supports rounds, client counts, differential privacy and quantization. It does not accept a hospital allow-list, local epochs or batch size.</Notice>
          </Panel>
          <Panel title="Process monitor" description="Select a process to open its ticket-authenticated live stream.">
            <div className="form-field">
              <span>Process</span>
              <select value={selectedId} onChange={(event) => setSelectedId(event.target.value)}>
                <option value="">Select a process</option>
                {(data?.processes || []).map((process) => <option key={process.process_id} value={process.process_id}>{process.process_type} · {process.process_id} · {process.status}</option>)}
              </select>
            </div>
            {activeProcess && <div className="process-inline"><StatusBadge value={activeProcess.status} /><span>{activeProcess.command || activeProcess.process_type}</span></div>}
            <div className="terminal-output" aria-live="polite">
              {socket.error && <div className="terminal-error">{socket.error}</div>}
              {!logLines.length && <div className="terminal-placeholder">{selectedId ? "Waiting for process events…" : "Select a process to view logs."}</div>}
              {logLines.map((line, index) => <div className="terminal-line" key={`${index}-${String(line).slice(0, 32)}`}>{typeof line === "string" ? line : JSON.stringify(line)}</div>)}
            </div>
          </Panel>
        </div>
        <Panel title="Connected client agents" description="Status and heartbeat are backend-reported; this endpoint does not expose per-run participation.">
          <DataTable rows={data?.agents || []} sortable pageSize={10} columns={[
            { key: "agent_name", label: "Agent" },
            { key: "hospital_id", label: "Hospital ID" },
            { key: "status", label: "Connection", render: (value) => <StatusBadge value={value} /> },
            { key: "last_heartbeat", label: "Last heartbeat", render: (value) => formatDate(value) },
          ]} emptyTitle="No registered agents" />
        </Panel>
        <Notice tone="info">The endpoint exposes stored metrics and current agent heartbeats, but not live round progress or the set of hospitals participating in a running server round.</Notice>
        <Panel title="Processes" action={<button className="button button-outline" onClick={refresh}><RefreshCw size={14} /> Refresh</button>}>
          <DataTable rows={data?.processes || []} sortable pageSize={10} columns={[
            { key: "process_type", label: "Type" },
            { key: "process_id", label: "Process ID" },
            { key: "status", label: "Status", render: (value) => <StatusBadge value={value} /> },
            { key: "started_at", label: "Started", render: (value) => formatDate(value) },
          ]} onRowClick={(row) => setSelectedId(row.process_id)} />
        </Panel>
      </DataState>
    </>
  );
}

export function AdminExperimentHistoryPage() {
  const { data, loading, error, refresh } = useApiData(() => loadAdminSources({
    experiments: api.adminExperiments,
    processes: api.adminProcesses,
    settings: api.adminSettings,
    hospitals: api.adminHospitals,
    metrics: api.adminGlobalMetrics,
  }));
  usePeriodicRefresh(refresh);
  const action = useAction();
  const [selectedCodes, setSelectedCodes] = useState(() => readParticipantCodes());
  const [activeRun, setActiveRun] = useState(null);
  const [runId, setRunId] = useState(`run-${Date.now().toString(36)}`);
  const [experimentName, setExperimentName] = useState("");
  const [serverAddress, setServerAddress] = useState("");
  const [rounds, setRounds] = useState(1);
  const [targetClients, setTargetClients] = useState(2);
  const [runValidationError, setRunValidationError] = useState("");
  const [preview, setPreview] = useState(null);
  const [previewError, setPreviewError] = useState("");
  const initializedSettings = useRef(false);
  useEffect(() => {
    const settings = data?.settings?.data?.settings;
    if (settings && !initializedSettings.current) {
      setServerAddress(settings.FL_SERVER_ADDRESS?.value || "");
      setRounds(Number(settings.NUM_ROUNDS?.value || 1));
      setTargetClients(Number(settings.TARGET_CLIENTS?.value || 2));
      initializedSettings.current = true;
    }
  }, [data?.settings?.data?.settings]);
  useEffect(() => {
    const hospitals = data?.hospitals?.data;
    if (!hospitals) return;
    const availableCodes = new Set(hospitals.filter((hospital) => hospital.is_active).map((hospital) => hospital.code));
    setSelectedCodes((current) => current.filter((code) => availableCodes.has(code)));
  }, [data?.hospitals?.data]);
  useEffect(() => {
    writeParticipantCodes(selectedCodes);
  }, [selectedCodes]);
  const start = async (event) => {
    event.preventDefault();
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(runId)) {
      setRunValidationError("Run ID must be 1–64 letters, numbers, dots, underscores or hyphens, and start with a letter or number.");
      return;
    }
    if (!experimentName.trim() || experimentName.length > 128) {
      setRunValidationError("Experiment name is required and must be 128 characters or fewer.");
      return;
    }
    if (!serverAddress.trim() || serverAddress.length > 200) {
      setRunValidationError("Flower server address is required and must be 200 characters or fewer.");
      return;
    }
    if (!Number.isInteger(Number(rounds)) || Number(rounds) < 1 || Number(rounds) > 500
      || !Number.isInteger(Number(targetClients)) || Number(targetClients) < 2 || Number(targetClients) > 50) {
      setRunValidationError("Rounds must be from 1 to 500 and target clients must be from 2 to 50.");
      return;
    }
    if (!hospitalsLoaded || !launchCodes.length || launchCodes.length !== selectedCodes.length) {
      setRunValidationError("Select at least one active hospital on Training Configuration before launching.");
      return;
    }
    setRunValidationError("");
    const fixedConfig = "The tracked orchestrator currently starts clients with 2 local epochs, batch size 32, DP disabled and quantization enabled; those values are fixed by the backend route.";
    if (!window.confirm(`Start "${experimentName.trim()}" for ${launchCodes.length} selected hospital(s), ${rounds} rounds and ${targetClients} target clients?\n\n${fixedConfig}`)) return;
    const result = await action.run(() => api.orchestrateExperiment({
      run_id: runId,
      experiment_name: experimentName.trim(),
      server_address: serverAddress.trim(),
      num_rounds: Number(rounds),
      target_clients: Number(targetClients),
      hospital_codes: launchCodes.join(","),
    }), "Tracked experiment launch request completed.");
    if (result) {
      setActiveRun(result);
      setRunId(`run-${Date.now().toString(36)}`);
      refresh();
    }
  };
  const stop = async (id) => {
    if (!window.confirm(`Stop tracked experiment ${id}?`)) return;
    const result = await action.run(() => api.stopExperiment(id), "Experiment stop requested.");
    if (result) {
      setActiveRun(result);
      refresh();
    }
  };
  const openResult = async (entry) => {
    setPreviewError("");
    setPreview(null);
    try {
      const result = await api.adminWorkspaceView("experiments", entry.rel_path);
      setPreview({ name: entry.name, result });
    } catch (reason) {
      setPreviewError(reason.message || "Unable to load this result.");
    }
  };
  const processes = sourceData(data, "processes", { processes: [] }).processes || [];
  const experimentListing = sourceData(data, "experiments", null);
  const experimentEntries = experimentListing?.entries || [];
  const hospitals = sourceData(data, "hospitals", []);
  const activeHospitalCodes = new Set(hospitals.filter((hospital) => hospital.is_active).map((hospital) => hospital.code));
  const launchCodes = selectedCodes.filter((code) => activeHospitalCodes.has(code));
  const hospitalsLoaded = Array.isArray(data?.hospitals?.data);
  const participantNames = selectedCodes.map((code) => (
    hospitals.find((hospital) => hospital.code === code)?.name || code
  ));
  const metrics = sourceData(data, "metrics", null);
  const rows = metricsToRows(metrics);

  return (
    <>
      <PageHeader eyebrow="Research" title="Experiment history" description="Review available experiment workspace artifacts, active backend processes and the latest recorded global metrics." />
      <DataState loading={loading} error={error} refresh={refresh}>
        <SourceErrors sources={data} labels={{
          experiments: "Experiment artifacts",
          processes: "Process state",
          settings: "Training settings",
          hospitals: "Hospital records",
          metrics: "Recorded metrics",
        }} />
        <Panel title="Launch a tracked experiment" description="Uses the active hospital selection from Training Configuration and the backend's tracked orchestration endpoint.">
          <form onSubmit={start}>
            <div className="settings-grid">
              <FormField label="Run ID"><input required maxLength="64" value={runId} onChange={(event) => setRunId(event.target.value)} /></FormField>
              <FormField label="Experiment name"><input required maxLength="128" value={experimentName} onChange={(event) => setExperimentName(event.target.value)} /></FormField>
              <FormField label="Flower server address"><input required maxLength="200" value={serverAddress} onChange={(event) => setServerAddress(event.target.value)} /></FormField>
              <FormField label="Rounds"><input type="number" min="1" max="200" step="1" value={rounds} onChange={(event) => setRounds(event.target.value)} /></FormField>
              <FormField label="Target clients"><input type="number" min="2" max="50" step="1" value={targetClients} onChange={(event) => setTargetClients(event.target.value)} /></FormField>
              <FormField label="Selected hospitals" hint="Change participants on Training Configuration.">
                <input readOnly value={participantNames.join(", ")} placeholder="No hospitals selected" />
              </FormField>
            </div>
            {runValidationError && <Notice tone="error">{runValidationError}</Notice>}
            <Notice tone="warning">This route uses fixed client defaults: 2 local epochs, batch size 32, differential privacy off and quantization on. The backend has no experiment-run history/list endpoint; the current launch response can be stopped here while this page remains open.</Notice>
            <div className="form-actions"><Feedback error={action.error} message={action.message} /><ActionButton busy={action.busy} type="submit" disabled={!hospitalsLoaded || !launchCodes.length}>Start tracked experiment</ActionButton><Link className="button button-outline" to="/admin/config">Configure participants</Link></div>
          </form>
        </Panel>
        {activeRun && <Panel title="Current launch response">
          <div className="service-grid">
            <div className="service-row"><span>Run ID</span><strong>{activeRun.run_id}</strong></div>
            <div className="service-row"><span>Backend status</span><StatusBadge value={activeRun.status} /></div>
          </div>
          {activeRun.notified_agents && <DataTable rows={Object.entries(activeRun.notified_agents).map(([hospital_code, notified]) => ({ hospital_code, notified }))} columns={[
            { key: "hospital_code", label: "Hospital" },
            { key: "notified", label: "Start command", render: (value) => <StatusBadge value={value ? "Delivered" : "Not delivered"} /> },
          ]} />}
          {["starting_server", "waiting_for_clients", "running", "stopping"].includes(String(activeRun.status).toLowerCase()) && (
            <div className="form-actions"><ActionButton variant="danger" busy={action.busy} onClick={() => stop(activeRun.run_id)}>Stop tracked experiment</ActionButton></div>
          )}
        </Panel>}
        <div className="content-grid content-grid-wide">
          <Panel title="Experiment workspace artifacts" description="Files and folders returned by the admin workspace listing; these are not persisted run records.">
            <DataTable rows={experimentEntries} sortable pageSize={10} columns={[
              { key: "name", label: "Name" },
              { key: "is_dir", label: "Type", render: (value) => value ? "Folder" : "File" },
              { key: "size_bytes", label: "Size", render: (value) => value ? `${formatNumber(value / 1024, 1)} KB` : "—" },
              { key: "modified_at", label: "Modified", render: (value) => formatDate(value) },
              { key: "viewable", label: "Details", sortable: false, render: (_, entry) => entry.viewable && !String(entry.mime || "").startsWith("image/")
                ? <button className="text-button" onClick={() => openResult(entry)}>Preview</button>
                : "—" },
            ]} emptyTitle="No experiment artifacts available" />
            {previewError && <Notice tone="error">{previewError}</Notice>}
            {preview && <div className="result-preview">
              <div className="artifact-heading"><strong>{preview.name}</strong><button className="text-button" onClick={() => setPreview(null)}>Close preview</button></div>
              <pre className="data-pre">{typeof (preview.result?.content ?? preview.result) === "string"
                ? (preview.result?.content ?? preview.result)
                : JSON.stringify(preview.result?.content ?? preview.result, null, 2)}</pre>
            </div>}
          </Panel>
          <Panel title="Latest recorded metrics" description={metrics?.suffix ? `Global metrics for ${metrics.suffix}; not tied to an individual history record.` : "Only backend-recorded metrics are shown."}>
            {metrics?.status === "unavailable" && <Notice tone="warning">{metrics.message}</Notice>}
            <LineChart data={rows} series={[{ key: "accuracy", label: "Accuracy", color: "#0f8b8d" }]} />
          </Panel>
        </div>
        <Panel title="Backend-managed process history" description="The process API is in-memory and may not include completed or restarted-server runs.">
          <DataTable rows={processes} sortable pageSize={10} columns={[
            { key: "process_type", label: "Process" },
            { key: "process_id", label: "Process ID" },
            { key: "status", label: "Status", render: (value) => <StatusBadge value={value} /> },
            { key: "started_at", label: "Started", render: (value) => formatDate(value) },
          ]} />
        </Panel>
      </DataState>
    </>
  );
}

export function AdminModelStudioPage() {
  const { data, loading, error, refresh } = useApiData(() => loadAdminSources({
    metrics: api.adminGlobalMetrics,
    updates: () => api.adminModelUpdates(100),
    outputs: api.adminOutputs,
  }));
  const [query, setQuery] = useState("");
  const [reviewFilter, setReviewFilter] = useState("all");
  const metrics = sourceData(data, "metrics", null);
  const updates = sourceData(data, "updates", []);
  const outputs = sourceData(data, "outputs", null);
  const rows = metricsToRows(metrics);
  const filteredUpdates = updates.filter((item) => {
    const reviewStatus = getModelReviewStatus(item.status).toLowerCase();
    const matchesText = `${item.hospital_name} ${item.status} ${item.round_number}`.toLowerCase().includes(query.toLowerCase());
    const matchesReview = reviewFilter === "all" || reviewStatus === reviewFilter;
    return matchesText && matchesReview;
  });
  const modelFiles = outputs?.sections?.find((section) => section.root === "models")?.entries || [];
  const registry = Array.isArray(outputs?.model_registry) ? outputs.model_registry : [];
  const registryColumns = registry.length
    ? Object.keys(registry[0]).slice(0, 8).map((key) => ({ key, label: key.replaceAll("_", " ") }))
    : [];

  return (
    <>
      <PageHeader eyebrow="Models" title="Model studio" description="Inspect actual model-update records, available model files and recorded global metrics." />
      <DataState loading={loading} error={error} refresh={refresh}>
        <SourceErrors sources={data} labels={{ metrics: "Recorded metrics", updates: "Model updates", outputs: "Model files and registry" }} />
        <div className="content-grid content-grid-wide">
          <Panel title="Recorded global performance" description={metrics?.suffix ? `Run ${metrics.suffix}` : "No active run selected."}>
            {metrics?.status === "unavailable" && <Notice tone="warning">{metrics.message}</Notice>}
            <LineChart data={rows} series={[
              { key: "accuracy", label: "Accuracy", color: "#0f8b8d" },
            ]} />
          </Panel>
          <Panel title="Available model files" description="Files returned by the admin workspace output summary.">
            <DataTable rows={modelFiles} sortable pageSize={8} columns={[
              { key: "name", label: "File" },
              { key: "size_bytes", label: "Size", render: (value) => value ? `${formatNumber(value / 1024, 1)} KB` : "—" },
              { key: "modified_at", label: "Modified", render: (value) => formatDate(value) },
            ]} emptyTitle="No model files listed" />
          </Panel>
        </div>
        <Panel title="Global model registry" description="Registry rows are read from the backend's model registry file, when present.">
          {registryColumns.length
            ? <DataTable rows={registry} sortable pageSize={10} columns={registryColumns} />
            : <EmptyState title="No registry records available" detail="The backend did not return model registry rows." />}
        </Panel>
        <Panel
          title="Received model updates"
          description="Review state is displayed from the backend status field. This UI cannot approve, reject or promote models."
          action={<div className="table-filters">
            <input aria-label="Search model updates" placeholder="Search hospital, round or status" value={query} onChange={(event) => setQuery(event.target.value)} />
            <select aria-label="Filter by review state" value={reviewFilter} onChange={(event) => setReviewFilter(event.target.value)}>
              <option value="all">All review states</option>
              <option value="approved">Approved</option>
              <option value="rejected">Rejected</option>
              <option value="unreviewed">Unreviewed</option>
            </select>
          </div>}
        >
          <DataTable rows={filteredUpdates} sortable pageSize={10} columns={[
            { key: "hospital_name", label: "Hospital" },
            { key: "round_number", label: "Round" },
            { key: "received_at", label: "Received", render: (value) => formatDate(value) },
            { key: "update_size_mb", label: "Size", render: (value) => value == null ? "—" : `${formatNumber(value)} MB` },
            { key: "is_quantized", label: "Quantized", render: (value) => value ? "Yes" : "No" },
            { key: "has_dp_noise", label: "DP noise", render: (value) => value ? "Yes" : "No" },
            { key: "update_quality_score", label: "Quality", render: (value) => value == null ? "—" : formatNumber(value) },
            { key: "status", label: "Backend status", render: (value) => <StatusBadge value={value} /> },
            { key: "review", label: "Review state", sortable: false, render: (_, item) => <StatusBadge value={getModelReviewStatus(item.status)} /> },
          ]} emptyTitle="No model updates match these filters" />
        </Panel>
        <Notice tone="warning">The backend has no checkpoint approval/rejection or model-promotion endpoint. Model files and update records are shown for inspection only; no deployment action is offered.</Notice>
      </DataState>
    </>
  );
}

export function AdminTrustPage() {
  const { data, loading, error, refresh } = useApiData(() => Promise.all([
    api.adminTrustDistribution(), api.adminHospitals(),
    api.adminAuditLogs({ limit: 100, event_type: "Trust Score Update" }),
  ]).then(([distribution, hospitals, history]) => ({ distribution, hospitals, history })));
  const action = useAction();
  const [validationError, setValidationError] = useState("");
  const update = async (hospital, trust_status, trust_score) => {
    const score = Number(trust_score);
    if (!String(trust_score).trim() || !Number.isFinite(score) || score < 0 || score > 1) {
      setValidationError("Trust score must be a number from 0 to 1.");
      return;
    }
    setValidationError("");
    if (!window.confirm(`Update ${hospital.name}'s trust classification to ${trust_status} and score to ${trust_score}?`)) return;
    const result = await action.run(() => api.updateHospitalTrust(hospital.id, trust_status, score), `Trust status updated for ${hospital.name}.`);
    if (result) refresh();
  };
  const distribution = data?.distribution || {};
  return (
    <>
      <PageHeader eyebrow="Governance" title="Trust & reputation" description="Display backend-stored trust scores, classifications and recorded trust-change audit events." />
      <DataState loading={loading} error={error} refresh={refresh}>
        <div className="metric-grid metric-grid-four">
          {Object.entries(distribution).map(([key, info]) => <MetricCard key={key} label={key} value={info.count} note={info.min != null ? `Score floor ${info.min}` : info.max != null ? `Score ceiling ${info.max}` : undefined} icon={ShieldCheck} />)}
        </div>
        <Feedback error={action.error} message={action.message} />
        {validationError && <Notice tone="error">{validationError}</Notice>}
        <Panel title="Hospital trust records" description="Trust score and status updates use the admin-only trust-status endpoint.">
          <DataTable rows={data?.hospitals || []} sortable pageSize={10} columns={[
            { key: "name", label: "Hospital" },
            { key: "code", label: "Code" },
            { key: "trust_score", label: "Stored trust score", render: (value) => value == null ? "—" : formatNumber(value) },
            { key: "trust_status", label: "Classification", render: (value) => <StatusBadge value={value} /> },
            { key: "last_seen", label: "Last seen", render: (value) => formatDate(value) },
            { key: "id", label: "Update", render: (_, hospital) => <TrustEditor hospital={hospital} busy={action.busy} onSave={update} /> },
          ]} />
        </Panel>
        <Panel title="Trust change history" description="Audit events provide descriptions and timestamps, not historical score values or an aggregation breakdown.">
          <DataTable rows={data?.history || []} sortable pageSize={8} columns={[
            { key: "timestamp", label: "Time", render: (value) => formatDate(value) },
            { key: "hospital_name", label: "Hospital" },
            { key: "description", label: "Recorded change" },
            { key: "username", label: "Administrator" },
            { key: "status", label: "Result", render: (value) => <StatusBadge value={value} /> },
          ]} emptyTitle="No trust changes recorded" />
        </Panel>
        <Notice tone="info">The backend provides current scores and classifications plus trust-change audit descriptions. It does not expose a score time series or model aggregation contribution history.</Notice>
      </DataState>
    </>
  );
}

function TrustEditor({ hospital, busy, onSave }) {
  const [status, setStatus] = useState(hospital.trust_status);
  const [score, setScore] = useState(hospital.trust_score ?? 0);
  useEffect(() => {
    setStatus(hospital.trust_status);
    setScore(hospital.trust_score ?? 0);
  }, [hospital.trust_status, hospital.trust_score]);
  return (
    <div className="inline-editor">
      <select value={status} onChange={(event) => setStatus(event.target.value)}>
        {["Trusted", "Suspicious", "Untrusted", "Inactive"].map((item) => <option key={item}>{item}</option>)}
      </select>
      <input type="number" min="0" max="1" step="0.01" value={score} onChange={(event) => setScore(event.target.value)} aria-label={`Trust score for ${hospital.name}`} />
      <button className="button button-small button-outline" disabled={busy} onClick={() => onSave(hospital, status, score)}>Save</button>
    </div>
  );
}

export function AdminHospitalsPage() {
  const { data, loading, error, refresh } = useApiData(api.adminHospitals);
  const action = useAction();
  const [query, setQuery] = useState("");
  const [validationError, setValidationError] = useState("");
  const [form, setForm] = useState({
    name: "", code: "", location: "", contact_email: "", contact_phone: "",
    admin_username: "", admin_password: "", admin_full_name: "", admin_email: "",
  });
  const setField = (key) => (event) => setForm((current) => ({ ...current, [key]: event.target.value }));
  const removeHospital = async (hospital) => {
    const confirmed = window.confirm(
      `Permanently delete ${hospital.name} (${hospital.code})? This removes its hospital accounts, agents, experiment participation, and hospital-specific training records. Detached audit history is retained. This cannot be undone.`,
    );
    if (!confirmed) return;
    const result = await action.run(
      () => api.deleteHospital(hospital.id),
      `Hospital ${hospital.name} was permanently deleted.`,
    );
    if (result) refresh();
  };
  const submit = async (event) => {
    event.preventDefault();
    if (form.name.trim().length < 2 || form.code.trim().length < 2
      || form.code.includes(",") || form.admin_username.trim().length < 3 || form.admin_password.length < 6
      || form.admin_full_name.trim().length < 2) {
      setValidationError("Provide a hospital name and code without commas, an initial username and full name, and a password of at least 6 characters.");
      return;
    }
    setValidationError("");
    if (!window.confirm(`Create hospital "${form.name.trim()}" and its initial hospital-user account?`)) return;
    const payload = {
      ...form,
      name: form.name.trim(),
      code: form.code.trim(),
      location: form.location.trim(),
      contact_email: form.contact_email.trim(),
      contact_phone: form.contact_phone.trim(),
      admin_username: form.admin_username.trim(),
      admin_full_name: form.admin_full_name.trim(),
      admin_email: form.admin_email.trim() || null,
    };
    const result = await action.run(() => api.createHospital(payload), "Hospital and initial account created.");
    if (result) {
      setForm({ name: "", code: "", location: "", contact_email: "", contact_phone: "", admin_username: "", admin_password: "", admin_full_name: "", admin_email: "" });
      setValidationError("");
      refresh();
    }
  };
  const hospitals = data || [];
  const filteredHospitals = hospitals.filter((hospital) => (
    `${hospital.name} ${hospital.code} ${hospital.location || ""} ${hospital.contact_email || ""}`
      .toLowerCase()
      .includes(query.toLowerCase())
  ));
  return (
    <>
      <PageHeader eyebrow="Network" title="Hospital management" description="Register hospitals, create initial accounts, and permanently remove a hospital with its associated records." />
      <Panel title="Register a hospital" description="Initial account credentials are sent to the backend and cleared from this form after successful creation.">
        <form onSubmit={submit}>
          <div className="settings-grid">
            <FormField label="Hospital name" hint="At least 2 characters">
              <input required minLength="2" maxLength="255" value={form.name} onChange={setField("name")} />
            </FormField>
            <FormField label="Hospital code" hint="2–50 characters; commas are not supported for tracked-run selection">
              <input required minLength="2" maxLength="50" value={form.code} onChange={setField("code")} />
            </FormField>
            <FormField label="Location"><input value={form.location} onChange={setField("location")} /></FormField>
            <FormField label="Contact email"><input type="email" value={form.contact_email} onChange={setField("contact_email")} /></FormField>
            <FormField label="Contact phone"><input value={form.contact_phone} onChange={setField("contact_phone")} /></FormField>
            <FormField label="Initial user full name"><input required minLength="2" maxLength="255" value={form.admin_full_name} onChange={setField("admin_full_name")} /></FormField>
            <FormField label="Initial username"><input required minLength="3" maxLength="100" value={form.admin_username} onChange={setField("admin_username")} /></FormField>
            <FormField label="Initial password" hint="At least 6 characters">
              <input required minLength="6" maxLength="255" type="password" autoComplete="new-password" value={form.admin_password} onChange={setField("admin_password")} />
            </FormField>
            <FormField label="User email"><input type="email" value={form.admin_email} onChange={setField("admin_email")} /></FormField>
          </div>
          {validationError && <Notice tone="error">{validationError}</Notice>}
          <div className="form-actions"><Feedback error={action.error} message={action.message} /><ActionButton busy={action.busy} type="submit">Create hospital</ActionButton></div>
        </form>
      </Panel>
      <DataState loading={loading} error={error} refresh={refresh}>
        <Panel title="Registered hospitals" action={<div className="table-filters"><input aria-label="Search hospitals" placeholder="Search hospitals" value={query} onChange={(event) => setQuery(event.target.value)} /></div>}>
          <DataTable rows={filteredHospitals} sortable pageSize={10} columns={[
            { key: "name", label: "Hospital" },
            { key: "code", label: "Code" },
            { key: "location", label: "Location" },
            { key: "is_active", label: "Account", render: (value) => <StatusBadge value={value ? "Active" : "Inactive"} /> },
            { key: "contact_email", label: "Contact email" },
            { key: "contact_phone", label: "Contact phone" },
            { key: "created_at", label: "Created", render: (value) => formatDate(value) },
            { key: "last_seen", label: "Last seen", render: (value) => formatDate(value) },
            { key: "id", label: "Actions", sortable: false, render: (_, hospital) => (
              <ActionButton
                variant="danger"
                busy={action.busy}
                onClick={() => removeHospital(hospital)}
                aria-label={`Permanently delete ${hospital.name}`}
              >
                <Trash2 size={14} /> Delete
              </ActionButton>
            ) },
          ]} emptyTitle="No hospitals match this search" />
        </Panel>
        <Feedback error={action.error} message={action.message} />
        <Notice tone="warning">Permanent deletion removes the hospital account, its users, agent credentials and sessions, participation links, and hospital-specific training records. Audit entries are preserved without the hospital or user association. Deletion is blocked during an active experiment or connected agent session.</Notice>
      </DataState>
    </>
  );
}

function AdminDetail({ label, value }) {
  return <div className="detail-row"><span>{label}</span><strong>{value ?? "—"}</strong></div>;
}

export function AdminSettingsPage() {
  const { user } = useAuth();
  const { data, loading, error, refresh } = useApiData(async () => {
    const [settings, audit, flStatus] = await Promise.all([
      api.adminSettings(), api.adminAuditLogs({ limit: 15 }), api.adminFlStatus(),
    ]);
    return { settings, audit, flStatus };
  });
  return (
    <>
      <PageHeader eyebrow="Platform" title="Settings & audit" description="Inspect runtime configuration, platform services, and recent administrative activity." />
      <DataState loading={loading} error={error} refresh={refresh}>
        <div className="content-grid content-grid-wide">
          <Panel title="Administrator account" description="Profile fields returned by the authenticated session endpoint.">
            <div className="detail-list">
              <AdminDetail label="Full name" value={user?.full_name} />
              <AdminDetail label="Username" value={user?.username} />
              <AdminDetail label="Email" value={user?.email} />
              <AdminDetail label="Role" value={user?.role} />
              <AdminDetail label="Account status" value={user?.is_active ? "Active" : "Inactive"} />
            </div>
          </Panel>
          <Panel title="Federated server state">
            <div className="service-grid">
              <div className="service-row"><span>Flower server</span><StatusBadge value={data?.flStatus?.server_running ? "Running" : "Stopped"} /></div>
              <div className="service-row"><span>Metrics run</span><strong>{data?.flStatus?.active_suffix || "None"}</strong></div>
              <div className="service-row"><span>Server address</span><strong>{data?.flStatus?.env_config?.fl_server_address || "—"}</strong></div>
              <div className="service-row"><span>Rounds configured</span><strong>{data?.flStatus?.env_config?.total_rounds ?? "—"}</strong></div>
            </div>
          </Panel>
          <Panel title="Runtime configuration">
            <div className="compact-list">
              {Object.entries(data?.settings?.settings || {}).filter(([key]) => !isSensitiveSetting(key)).map(([key, item]) => (
                <div className="compact-row" key={key}><span>{key.replaceAll("_", " ")}</span><strong>{String(item.value)}</strong></div>
              ))}
            </div>
            <Notice tone="info">Secret, password, credential, API-key and token fields are suppressed from this view.</Notice>
            <p className="muted-copy">Edit these values on the Training Configuration page.</p>
          </Panel>
        </div>
        <Panel title="Recent audit events">
          <DataTable rows={data?.audit || []} sortable pageSize={10} columns={[
            { key: "timestamp", label: "Time", render: (value) => formatDate(value) },
            { key: "event_type", label: "Event" },
            { key: "description", label: "Description" },
            { key: "username", label: "User" },
            { key: "status", label: "Result", render: (value) => <StatusBadge value={value} /> },
          ]} />
        </Panel>
      </DataState>
    </>
  );
}
