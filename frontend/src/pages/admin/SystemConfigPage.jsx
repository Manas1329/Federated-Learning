import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Lock, RefreshCw, Save } from "lucide-react";
import { api } from "../../services/api";

export default function SystemConfigPage() {
  const [data, setData] = useState(null);
  const [draft, setDraft] = useState({});
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const loadConfig = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api.adminGetSystemConfig();
      setData(res);
      const initial = {};
      res.items.forEach((item) => {
        initial[item.key] = item.is_secret ? "" : item.value;
      });
      setDraft(initial);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadConfig();
  }, []);

  if (loading) return <div className="card">Loading system configuration...</div>;
  if (!data) return <div className="card">Failed to load configuration: {error}</div>;

  const dirtyKeys = data.items
    .filter((item) => {
      if (item.is_secret) return Boolean(draft[item.key]);
      return String(draft[item.key] ?? "") !== String(item.value ?? "");
    })
    .map((item) => item.key);

  const handleSave = async () => {
    if (dirtyKeys.length === 0) return;
    setSaving(true);
    setError("");
    setSuccess("");
    const updates = {};
    const expectedVersions = {};
    data.items.forEach((item) => {
      if (dirtyKeys.includes(item.key)) {
        updates[item.key] = draft[item.key];
        expectedVersions[item.key] = item.version;
      }
    });
    try {
      const res = await api.adminUpdateSystemConfig(updates, expectedVersions);
      setSuccess(
        `Saved ${res.updated_keys.length} setting(s).` +
          (res.restart_required_keys.length
            ? ` Restart required for: ${res.restart_required_keys.join(", ")}`
            : "")
      );
      await loadConfig();
    } catch (e) {
      setError(e.message);
    } finally {
      setSaving(false);
    }
  };

  const categories = [...new Set(data.items.map((i) => i.category))];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <div className="card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h2 style={{ fontSize: 18, fontWeight: 700 }}>System Configuration</h2>
          <p style={{ fontSize: 13, color: "var(--text-secondary)" }}>
            Allowlisted, validated, and encrypted-at-rest platform settings.
          </p>
        </div>
        <div style={{ display: "flex", gap: 10 }}>
          <button className="btn btn-ghost" onClick={loadConfig} disabled={saving}>
            <RefreshCw size={15} />
            <span>Reset</span>
          </button>
          <button
            className="btn btn-primary"
            onClick={handleSave}
            disabled={saving || dirtyKeys.length === 0}
          >
            <Save size={15} />
            <span>{saving ? "Saving..." : `Save Changes (${dirtyKeys.length})`}</span>
          </button>
        </div>
      </div>

      {data.active_experiment && (
        <div className="badge badge-warning" style={{ padding: "10px 14px" }}>
          <AlertTriangle size={16} />
          <span>An experiment is currently active. Experiment-locked settings cannot be modified.</span>
        </div>
      )}

      {data.restart_required_keys?.length > 0 && (
        <div className="badge badge-warning" style={{ padding: "10px 14px" }}>
          <AlertTriangle size={16} />
          <span>Restart required for: {data.restart_required_keys.join(", ")}</span>
        </div>
      )}

      {error && <div className="badge badge-danger" style={{ padding: "10px 14px" }}>{error}</div>}
      {success && (
        <div className="badge badge-success" style={{ padding: "10px 14px" }}>
          <CheckCircle2 size={16} />
          <span>{success}</span>
        </div>
      )}

      {categories.map((cat) => (
        <div key={cat} className="card">
          <h3 style={{ fontSize: 15, fontWeight: 700, marginBottom: 14 }}>{cat}</h3>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: 16 }}>
            {data.items
              .filter((i) => i.category === cat)
              .map((item) => {
                const locked = data.active_experiment && item.experiment_locked;
                return (
                  <div key={item.key} className="form-group" style={{ marginBottom: 0 }}>
                    <label className="form-label" style={{ display: "flex", justifyContent: "space-between" }}>
                      <span>{item.key}</span>
                      <span style={{ fontSize: 11, color: "var(--text-muted)" }}>{item.lifecycle}</span>
                    </label>
                    {item.type === "bool" ? (
                      <select
                        className="form-input"
                        disabled={locked}
                        value={draft[item.key] === "1" || draft[item.key] === true ? "1" : "0"}
                        onChange={(e) => setDraft({ ...draft, [item.key]: e.target.value })}
                      >
                        <option value="1">Enabled (1)</option>
                        <option value="0">Disabled (0)</option>
                      </select>
                    ) : item.type === "choice" ? (
                      <select
                        className="form-input"
                        disabled={locked}
                        value={draft[item.key] ?? ""}
                        onChange={(e) => setDraft({ ...draft, [item.key]: e.target.value })}
                      >
                        {item.choices.map((c) => (
                          <option key={c} value={c}>{c}</option>
                        ))}
                      </select>
                    ) : (
                      <input
                        className="form-input"
                        type={item.is_secret ? "password" : item.type === "int" || item.type === "float" ? "number" : "text"}
                        disabled={locked}
                        placeholder={item.is_secret ? (item.is_configured ? "Configured (enter new value to replace)" : "Not configured") : ""}
                        value={draft[item.key] ?? ""}
                        onChange={(e) => setDraft({ ...draft, [item.key]: e.target.value })}
                      />
                    )}
                    <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 4 }}>
                      {locked && <Lock size={11} style={{ marginRight: 4 }} />}
                      {item.description}
                    </div>
                  </div>
                );
              })}
          </div>
        </div>
      ))}

      <div className="card">
        <h3 style={{ fontSize: 15, fontWeight: 700, marginBottom: 12 }}>Configuration Change History</h3>
        {data.audit_history.length === 0 ? (
          <p style={{ fontSize: 13, color: "var(--text-muted)" }}>No configuration changes recorded yet.</p>
        ) : (
          <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13 }}>
            <thead>
              <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border-subtle)" }}>
                <th style={{ padding: "8px 6px" }}>Key</th>
                <th style={{ padding: "8px 6px" }}>Old</th>
                <th style={{ padding: "8px 6px" }}>New</th>
                <th style={{ padding: "8px 6px" }}>Admin</th>
                <th style={{ padding: "8px 6px" }}>Timestamp</th>
              </tr>
            </thead>
            <tbody>
              {data.audit_history.map((a) => (
                <tr key={a.id} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                  <td style={{ padding: "8px 6px", fontWeight: 600 }}>{a.key}</td>
                  <td style={{ padding: "8px 6px" }}>{a.old_value}</td>
                  <td style={{ padding: "8px 6px" }}>{a.new_value}</td>
                  <td style={{ padding: "8px 6px" }}>{a.changed_by}</td>
                  <td style={{ padding: "8px 6px", color: "var(--text-muted)" }}>{a.changed_at}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
