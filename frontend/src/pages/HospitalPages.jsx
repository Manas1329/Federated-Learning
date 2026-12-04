import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Activity, Cpu, Database, LockKeyhole, RefreshCw, ShieldCheck,
} from "lucide-react";
import { api } from "../services/api";
import { useAuth } from "../context/AuthContext";
import { useAction } from "../hooks/useAction";
import { useApiData } from "../hooks/useApiData";
import { useLiveSocket } from "../hooks/useLiveSocket";
import {
  ActionButton, DataState, DataTable, EmptyState, Feedback, LineChart,
  MetricCard, Notice, PageHeader, Panel, StatusBadge, formatDate, formatNumber,
} from "../components/ui";

function usePeriodicRefresh(refresh, interval = 12000) {
  useEffect(() => {
    const timer = window.setInterval(refresh, interval);
    return () => window.clearInterval(timer);
  }, [refresh, interval]);
}

function curveRows(curve) {
  if (!curve || !Array.isArray(curve.rounds)) return [];
  return curve.rounds.map((round, index) => ({
    round,
    accuracy: curve.accuracies?.[index],
    loss: curve.losses?.[index],
  })).filter((row) => row.accuracy !== null && row.accuracy !== undefined);
}

function processLogs(messages, processId) {
  return messages.flatMap((message) => {
    if (message.process_id && message.process_id !== processId) return [];
    if (message.type === "process_history") {
      return (message.logs || []).map((line, index) => ({
        key: `history:${message.process_id}:${index}:${String(line)}`,
        line,
      }));
    }
    if (message.type === "process_log") {
      return [{
        key: `log:${message.process_id}:${message.timestamp}:${message.line}`,
        line: message.timestamp ? `${formatDate(message.timestamp)}  ${message.line}` : message.line,
      }];
    }
    if (message.type === "process_status") {
      return [{
        key: `status:${message.process_id}:${message.timestamp}`,
        line: `Process status: ${message.status}`,
      }];
    }
    return [];
  });
}

export function HospitalOverviewPage() {
  const { data, loading, error, refresh } = useApiData(async () => {
    const [profile, status, curve, processes, activity] = await Promise.all([
      api.hospitalProfile(),
      api.hospitalTrainingStatus(),
      api.hospitalMetrics(),
      api.hospitalProcesses(),
      api.hospitalActivity(8),
    ]);
    return {
      profile,
      status,
      curve,
      processes: processes.processes || [],
      activity: activity || [],
    };
  });
  usePeriodicRefresh(refresh);
  const chartRows = useMemo(() => curveRows(data?.curve), [data?.curve]);
  const currentMetric = chartRows[chartRows.length - 1];
  return (
    <>
      <PageHeader eyebrow="Hospital workspace" title={data?.profile?.name || "Hospital overview"} description="Your hospital account, backend-managed client process, and recorded hospital metrics." actions={<button className="button button-outline" onClick={refresh}><RefreshCw size={15} /> Refresh</button>} />
      <DataState loading={loading} error={error} refresh={refresh}>
        <div className="metric-grid">
          <MetricCard label="Trust score" value={data?.profile?.trust_score == null ? "—" : formatNumber(data.profile.trust_score)} note={data?.profile?.trust_status || "No status"} icon={ShieldCheck} tone="teal" />
          <MetricCard label="Backend-managed FL process" value={data?.status?.client_running ? "Running" : "Stopped"} note="Separate from the laptop agent" icon={Activity} tone={data?.status?.client_running ? "green" : "blue"} />
          <MetricCard label="Latest recorded accuracy" value={currentMetric ? `${formatNumber(currentMetric.accuracy)}%` : "—"} note={currentMetric ? `Round ${currentMetric.round}` : "No recorded metric"} icon={Cpu} />
          <MetricCard label="Hospital code" value={data?.profile?.code || "—"} icon={Database} tone="violet" />
        </div>
        <div className="content-grid content-grid-wide">
          <Panel title="Local training measurements" description={data?.curve?.suffix ? `Metrics run ${data.curve.suffix}` : "Values are read from this hospital's metrics only."}>
            {data?.curve?.status === "unavailable" && <Notice tone="warning">{data.curve.message}</Notice>}
            <LineChart data={chartRows} series={[
              { key: "accuracy", label: "Accuracy", color: "#0f8b8d" },
            ]} />
          </Panel>
          <Panel title="Backend-managed client processes" description="This process status does not report the separately deployed laptop agent's registration or heartbeat.">
            <div className="process-summary">
              <span className={`connection-orb ${data?.status?.client_running ? "is-live" : ""}`} />
              <div><strong>{data?.status?.client_running ? "Process running" : "No running process"}</strong><small>{data?.profile?.code || "Hospital client"}</small></div>
            </div>
            <div className="compact-list">
              {(data?.processes || []).slice(0, 4).map((process) => (
                <div className="compact-row" key={process.process_id}><span>{process.process_type || process.process_id}</span><StatusBadge value={process.status} /></div>
              ))}
              {!data?.processes?.length && <EmptyState title="No local processes" />}
            </div>
          </Panel>
        </div>
        <Panel title="Recent hospital activity">
          <DataTable rows={data?.activity || []} columns={[
            { key: "timestamp", label: "Time", render: (value) => formatDate(value) },
            { key: "event_type", label: "Event" },
            { key: "description", label: "Activity" },
            { key: "status", label: "Status", render: (value) => <StatusBadge value={value} /> },
          ]} pageSize={6} emptyTitle="No recent activity" />
        </Panel>
        <Notice tone="info">Hospital data requests are scoped by the authenticated account on the backend; this interface does not accept a hospital ID for data queries.</Notice>
      </DataState>
    </>
  );
}

export function HospitalConnectionPage() {
  const { data, loading, error, refresh } = useApiData(async () => {
    const [status, profile] = await Promise.all([api.hospitalTrainingStatus(), api.hospitalProfile()]);
    return { status, profile };
  });
  usePeriodicRefresh(refresh, 8000);
  return (
    <>
      <PageHeader eyebrow="Connectivity" title="Server connection" description="Review the configured server and the process state visible to this hospital account." actions={<button className="button button-outline" onClick={refresh}><RefreshCw size={15} /> Refresh</button>} />
      <DataState loading={loading} error={error} refresh={refresh}>
        <div className="content-grid content-grid-wide">
          <Panel title="Backend-managed FL process">
            <div className="process-summary">
              <span className={`connection-orb ${data?.status?.client_running ? "is-live" : ""}`} />
              <div><strong>{data?.status?.client_running ? "Process running" : "No running process"}</strong><small>Hospital code: {data?.profile?.code || "—"}</small></div>
            </div>
            <div className="compact-list">
              <div className="compact-row"><span>Server address</span><strong>{data?.status?.config?.server_address || "Not configured"}</strong></div>
              <div className="compact-row"><span>Quantization</span><StatusBadge value={data?.status?.config?.quantization_enabled ? "Enabled" : "Disabled"} /></div>
              <div className="compact-row"><span>Differential privacy epsilon</span><strong>{formatNumber(data?.status?.config?.dp_epsilon)}</strong></div>
            </div>
          </Panel>
          <Panel title="Laptop agent status">
            <EmptyState title="Agent heartbeat is not available here" detail="The backend has no hospital-user endpoint for registered-agent status, last heartbeat, or connection history. The agent APIs require agent credentials; this page never requests or displays them." />
          </Panel>
        </div>
        <Panel title="Start the hospital agent manually" description="Run this on the hospital laptop from the project environment. This page does not start a local Python process.">
          <Notice tone="warning">Obtain the one-time agent token from your administrator through your approved secure channel. Set AGENT_TOKEN locally using your organization's secret-handling method; never paste it into this website or commit it.</Notice>
          <pre className="data-pre">{`$env:BACKEND_URL = "http://<fastapi-host>:8000"
          $env:CLIENT_NAME = "<client-name-from-your-local-setup>"
$env:DATA_PATH = "<path-to-local-dataset>"
$env:AGENT_NAME = "<this-laptop-name>"
python -m deployment.agent.main`}</pre>
                    <p className="muted-copy">BACKEND_URL is the FastAPI server URL. The process status above belongs to the backend-managed Flower client route and is not the laptop agent heartbeat. Press Ctrl+C in the terminal to stop the agent.</p>
        </Panel>
      </DataState>
    </>
  );
}

export function HospitalConfigurationPage() {
  const { data, loading, error, refresh } = useApiData(async () => {
    const [profile, status, outputs] = await Promise.all([
      api.hospitalProfile(),
      api.hospitalTrainingStatus(),
      api.hospitalOutputs(),
    ]);
    const datasets = (outputs.sections || []).filter((section) =>
      section.label === "Dataset Root" || section.label?.startsWith("Dataset ("),
    );
    return { profile, status, datasets };
  });
  return (
    <>
      <PageHeader eyebrow="Configuration" title="My configuration" description="Review the hospital configuration currently exposed by the backend." />
      <DataState loading={loading} error={error} refresh={refresh}>
        <div className="content-grid content-grid-wide">
          <Panel title="Hospital profile">
            <div className="detail-list">
              <Detail label="Hospital" value={data?.profile?.name} />
              <Detail label="Hospital code" value={data?.profile?.code} />
              <Detail label="Location" value={data?.profile?.location} />
              <Detail label="Contact email" value={data?.profile?.contact_email} />
              <Detail label="Configured DP epsilon" value={data?.status?.config?.dp_epsilon} />
              <Detail label="Quantization" value={data?.profile?.quantization_enabled ? "Enabled" : "Disabled"} />
              <Detail label="Server address" value={data?.status?.config?.server_address} />
            </div>
          </Panel>
          <Panel title="Dataset metadata" description="Files returned by the authenticated hospital workspace summary; no dataset contents are uploaded by this page.">
            {(data?.datasets || []).length ? data.datasets.map((section) => (
              <div className="artifact-section" key={section.root}>
                <div className="artifact-heading"><strong>{section.label}</strong><span>{section.count} item(s)</span></div>
                <DataTable rows={section.entries || []} rowKey="path" columns={[
                  { key: "name", label: "Name" },
                  { key: "type", label: "Type" },
                  { key: "size", label: "Size" },
                  { key: "modified", label: "Modified", render: (value) => formatDate(value) },
                ]} emptyTitle="No dataset files returned" />
              </div>
            )) : <EmptyState title="No dataset metadata returned" />}
          </Panel>
        </div>
        <Notice tone="warning">Configuration is read-only. The backend has no hospital configuration update endpoint, no hospital-specific local-epoch/batch-size settings, and no trustworthy DP-enabled flag in the hospital status response. DP epsilon is shown as configured data only.</Notice>
      </DataState>
    </>
  );
}

export function HospitalTerminalPage() {
  const { data, loading, error, refresh } = useApiData(async () => {
    const [status, processData] = await Promise.all([api.hospitalTrainingStatus(), api.hospitalProcesses()]);
    return { status, processes: processData.processes || [] };
  });
  usePeriodicRefresh(refresh, 7000);
  const [selectedId, setSelectedId] = useState("");
  const socket = useLiveSocket(selectedId ? `/ws/process/${encodeURIComponent(selectedId)}` : "", Boolean(selectedId));
  const logs = processLogs(socket.messages, selectedId);
  const statusCurve = curveRows(data?.status?.metrics_curve);
  const latestMetric = statusCurve[statusCurve.length - 1];
  const action = useAction();
  const stopProcess = async () => {
    if (!selectedId) return;
    if (!window.confirm("Stop the selected hospital process?")) return;
    const result = await action.run(() => api.stopHospitalProcess(selectedId), "Process stop requested.");
    if (result) refresh();
  };
  return (
    <>
      <PageHeader eyebrow="Training" title="My training terminal" description="Monitor this hospital's processes and live process output." actions={<StatusBadge value={socket.status} />} />
      <DataState loading={loading} error={error} refresh={refresh}>
        <div className="metric-grid metric-grid-three">
          <MetricCard label="Client status" value={data?.status?.client_running ? "Running" : "Stopped"} icon={Activity} tone={data?.status?.client_running ? "green" : "blue"} />
          <MetricCard label="Local processes" value={data?.processes?.length || 0} icon={Cpu} tone="violet" />
          <MetricCard label="Latest recorded round" value={latestMetric?.round ?? "—"} note={latestMetric ? `Accuracy ${formatNumber(latestMetric.accuracy)}%` : "No recorded metric"} icon={Database} />
        </div>
        <div className="content-grid content-grid-wide">
          <Panel title="Local process list">
            <DataTable rows={data?.processes || []} columns={[
              { key: "process_type", label: "Type" },
              { key: "process_id", label: "Process ID" },
              { key: "status", label: "Status", render: (value) => <StatusBadge value={value} /> },
              { key: "started_at", label: "Started", render: (value) => formatDate(value) },
            ]} onRowClick={(row) => setSelectedId(row.process_id)} />
            <div className="form-actions"><span className="muted-copy">{selectedId ? `Selected: ${selectedId}` : "Select a process to open its authorized live stream."}</span><ActionButton variant="danger" disabled={!selectedId} busy={action.busy} onClick={stopProcess}>Stop selected process</ActionButton></div>
            <Feedback error={action.error} message={action.message} />
          </Panel>
          <Panel title="Live output" description={selectedId ? `Process ${selectedId}` : "Choose a process"}>
            <div className="terminal-output" aria-live="polite">
              {socket.error && <div className="terminal-error">{socket.error}</div>}
              {!logs.length && <div className="terminal-placeholder">No live log messages received.</div>}
              {logs.map((entry) => <div className="terminal-line" key={entry.key}>{typeof entry.line === "string" ? entry.line : JSON.stringify(entry.line)}</div>)}
            </div>
          </Panel>
        </div>
        <Notice tone="info">Process logs are authorized by the backend for the selected process and authenticated hospital. The hospital-user API does not expose a persisted experiment-participation history.</Notice>
      </DataState>
    </>
  );
}

export function HospitalModelsPage() {
  return (
    <>
      <PageHeader eyebrow="Artifacts" title="My models & prediction" description="Model registry and prediction actions are shown only when supported by the backend." />
      <Panel title="Hospital model access">
        <EmptyState title="Model approval and access data are unavailable" detail="There is no hospital-scoped model registry endpoint for approved or rejected models, versions, evaluation results, or downloads." />
        <Notice tone="warning">No model is marked approved here because the backend does not provide hospital-facing approval metadata. No prediction is performed, and this page does not upload files or X-ray images to the central server.</Notice>
      </Panel>
      <Panel title="Prediction capability">
        <EmptyState title="Local prediction is not implemented" detail="A hospital-side prediction mechanism has not been exposed or verified. Do not treat experimental checkpoints as approved models." />
      </Panel>
    </>
  );
}

export function HospitalHistoryPage() {
  const { data, loading, error, refresh } = useApiData(async () => {
    const [curve, activity, processes] = await Promise.all([
      api.hospitalMetrics(), api.hospitalActivity(100), api.hospitalProcesses(),
    ]);
    return { curve, activity, processes: processes.processes || [] };
  });
  usePeriodicRefresh(refresh);
  const rows = curveRows(data?.curve);
  return (
    <>
      <PageHeader eyebrow="Records" title="My training history" description="Recorded hospital metrics, activity, and backend-managed process records." />
      <DataState loading={loading} error={error} refresh={refresh}>
        <Panel title="Recorded training curve" description="No fallback sample metrics are substituted when records are absent.">
          {data?.curve?.status === "unavailable" && <Notice tone="warning">{data.curve.message}</Notice>}
          <LineChart data={rows} series={[
            { key: "accuracy", label: "Accuracy", color: "#0f8b8d" },
          ]} />
          {rows.length > 0 && <div className="chart-footnote">Last recorded loss: {formatNumber(rows[rows.length - 1].loss)}</div>}
        </Panel>
        <div className="content-grid content-grid-wide">
          <Panel title="Recent activity">
            <DataTable rows={data?.activity || []} columns={[
              { key: "timestamp", label: "Time", render: (value) => formatDate(value) },
              { key: "event_type", label: "Event" },
              { key: "description", label: "Description" },
              { key: "status", label: "Status", render: (value) => <StatusBadge value={value} /> },
            ]} />
          </Panel>
          <Panel title="Processes">
            <DataTable rows={data?.processes || []} columns={[
              { key: "process_type", label: "Type" },
              { key: "process_id", label: "ID" },
              { key: "started_at", label: "Started", render: (value) => formatDate(value) },
              { key: "status", label: "Status", render: (value) => <StatusBadge value={value} /> },
            ]} sortable pageSize={8} emptyTitle="No process records" />
          </Panel>
        </div>
        <Panel title="Experiment participation">
          <EmptyState title="Participation history is unavailable" detail="The backend has no persisted experiment-run endpoint or hospital-to-experiment participation relation to query." />
        </Panel>
        <Notice tone="warning">The backend does not provide persisted experiment runs or a hospital-specific participation history. The records above are hospital-scoped activity, process state, and metrics only.</Notice>
      </DataState>
    </>
  );
}

export function HospitalTrustPage() {
  const { data, loading, error, refresh } = useApiData(async () => {
    const [profile, activity] = await Promise.all([
      api.hospitalProfile(),
      api.hospitalActivity(100),
    ]);
    const trustHistory = (activity || []).filter((item) =>
      item.event_type?.toLowerCase().includes("trust"),
    );
    return { profile, trustHistory };
  });
  return (
    <>
      <PageHeader eyebrow="Governance" title="My trust score" description="Trust status and score reported for your authenticated hospital account." />
      <DataState loading={loading} error={error} refresh={refresh}>
        <div className="metric-grid metric-grid-three">
          <MetricCard label="Trust score" value={data?.profile?.trust_score == null ? "—" : formatNumber(data.profile.trust_score)} icon={ShieldCheck} tone="teal" />
          <MetricCard label="Trust status" value={data?.profile?.trust_status || "—"} icon={LockKeyhole} />
          <MetricCard label="Hospital account" value={data?.profile?.is_active ? "Active" : "Inactive"} icon={Activity} tone="violet" />
        </div>
        <Panel title="Trust history" description="Hospital-scoped audit events that reference trust or reputation changes.">
          <DataTable rows={data?.trustHistory || []} columns={[
            { key: "timestamp", label: "Time", render: (value) => formatDate(value) },
            { key: "event_type", label: "Event" },
            { key: "description", label: "Recorded explanation" },
            { key: "status", label: "Status", render: (value) => <StatusBadge value={value} /> },
          ]} pageSize={8} emptyTitle="No trust history available" />
        </Panel>
        <Notice tone="info">The backend provides the current stored trust score and status only. It does not expose a historical score series or aggregation contribution details.</Notice>
      </DataState>
    </>
  );
}

export function HospitalSettingsPage() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const { data, loading, error, refresh } = useApiData(async () => {
    const [profile, roots] = await Promise.all([
      api.hospitalProfile(),
      api.hospitalWorkspaceRoots(),
    ]);
    return { profile, roots: roots.roots || [] };
  });
  const signOut = async () => {
    await logout();
    navigate("/login", { replace: true });
  };
  return (
    <>
      <PageHeader eyebrow="Account" title="Settings" description="Authenticated account details, hospital identity, and session controls." actions={<button className="button button-outline" onClick={refresh}><RefreshCw size={15} /> Refresh</button>} />
      <DataState loading={loading} error={error} refresh={refresh}>
        <div className="content-grid content-grid-wide">
          <Panel title="Signed-in user">
            <div className="detail-list">
              <Detail label="Name" value={user?.full_name} />
              <Detail label="Username" value={user?.username} />
              <Detail label="Email" value={user?.email} />
              <Detail label="Role" value={user?.role} />
            </div>
          </Panel>
          <Panel title="Hospital account">
            <div className="detail-list">
              <Detail label="Name" value={data?.profile?.name} />
              <Detail label="Code" value={data?.profile?.code} />
              <Detail label="Contact email" value={data?.profile?.contact_email} />
              <Detail label="Contact phone" value={data?.profile?.contact_phone} />
              <Detail label="Created" value={formatDate(data?.profile?.created_at)} />
              <Detail label="Account status" value={data?.profile?.is_active ? "Active" : "Inactive"} />
            </div>
          </Panel>
          <Panel title="Available workspace areas">
            <div className="compact-list">{(data?.roots || []).map((root) => <div className="compact-row" key={root.key || root.id || root.name}><span>{root.label || root.name || root.key}</span><StatusBadge value="Available" /></div>)}</div>
          </Panel>
        </div>
        <Panel title="Session">
          <p className="muted-copy">Sign out of this authenticated hospital session on this device.</p>
          <ActionButton variant="outline" onClick={signOut}>Sign out</ActionButton>
        </Panel>
        <Notice tone="info">Account preferences and password changes are not exposed by the backend. Agent tokens and credentials are not displayed here.</Notice>
      </DataState>
    </>
  );
}

function Detail({ label, value }) {
  return <div className="detail-row"><span>{label}</span><strong>{value == null || value === "" ? "—" : String(value)}</strong></div>;
}
