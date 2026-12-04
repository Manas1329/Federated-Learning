import { useEffect, useState } from "react";
import { AlertTriangle, KeyRound, RotateCcw, Trash2 } from "lucide-react";
import { api } from "../../services/api";

export default function HospitalManagementPage() {
  const [hospitals, setHospitals] = useState([]);
  const [agents, setAgents] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [confirmHospital, setConfirmHospital] = useState(null);
  const [provisionedToken, setProvisionedToken] = useState(null);

  const loadData = async () => {
    setLoading(true);
    setError("");
    try {
      const [hList, aList] = await Promise.all([api.adminHospitals(), api.adminAgents()]);
      setHospitals(hList);
      setAgents(aList);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleDeactivate = async () => {
    if (!confirmHospital) return;
    setError("");
    try {
      await api.adminDeactivateHospital(confirmHospital.id);
      setConfirmHospital(null);
      await loadData();
    } catch (e) {
      setError(e.message);
      setConfirmHospital(null);
    }
  };

  const handleReactivate = async (hospitalId) => {
    setError("");
    try {
      await api.adminReactivateHospital(hospitalId);
      await loadData();
    } catch (e) {
      setError(e.message);
    }
  };

  const handleProvision = async (hospital) => {
    setError("");
    try {
      const res = await api.adminProvisionAgent(hospital.id, `${hospital.code.toLowerCase()}_laptop`);
      setProvisionedToken(res);
      await loadData();
    } catch (e) {
      setError(e.message);
    }
  };

  if (loading) return <div className="card">Loading hospitals...</div>;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 20 }}>
      <div className="card">
        <h2 style={{ fontSize: 18, fontWeight: 700, marginBottom: 4 }}>Hospital Management</h2>
        <p style={{ fontSize: 13, color: "var(--text-secondary)" }}>
          Manage hospital nodes, agent credentials, and safe soft-deletion (preserves research history).
        </p>
      </div>

      {error && <div className="badge badge-danger" style={{ padding: "10px 14px" }}>{error}</div>}

      {provisionedToken && (
        <div className="card" style={{ borderColor: "var(--status-success)" }}>
          <h3 style={{ fontSize: 15, fontWeight: 700, marginBottom: 6 }}>
            Agent Token Provisioned ({provisionedToken.hospital_code})
          </h3>
          <p style={{ fontSize: 13, color: "var(--text-secondary)", marginBottom: 8 }}>
            Copy this token now. It will never be displayed again:
          </p>
          <code style={{ display: "block", padding: 10, background: "#f1f5f9", borderRadius: 6, fontSize: 13 }}>
            {provisionedToken.plaintext_token}
          </code>
          <button className="btn btn-ghost" style={{ marginTop: 10 }} onClick={() => setProvisionedToken(null)}>
            Dismiss
          </button>
        </div>
      )}

      <div className="card">
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 13.5 }}>
          <thead>
            <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border-subtle)" }}>
              <th style={{ padding: "10px 8px" }}>Hospital</th>
              <th style={{ padding: "10px 8px" }}>Code</th>
              <th style={{ padding: "10px 8px" }}>Status</th>
              <th style={{ padding: "10px 8px" }}>Trust</th>
              <th style={{ padding: "10px 8px" }}>Agents</th>
              <th style={{ padding: "10px 8px" }}>Actions</th>
            </tr>
          </thead>
          <tbody>
            {hospitals.map((h) => {
              const hAgents = agents.filter((a) => a.hospital_id === h.id);
              return (
                <tr key={h.id} style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                  <td style={{ padding: "10px 8px", fontWeight: 600 }}>{h.name}</td>
                  <td style={{ padding: "10px 8px" }}>{h.code}</td>
                  <td style={{ padding: "10px 8px" }}>
                    <span className={`badge ${h.is_active ? "badge-success" : "badge-danger"}`}>
                      {h.is_active ? "Active" : "Deactivated"}
                    </span>
                  </td>
                  <td style={{ padding: "10px 8px" }}>{h.trust_status} ({h.trust_score?.toFixed(2)})</td>
                  <td style={{ padding: "10px 8px" }}>
                    {hAgents.length === 0 ? "None" : hAgents.map((a) => `${a.agent_name} (${a.status})`).join(", ")}
                  </td>
                  <td style={{ padding: "10px 8px", display: "flex", gap: 8 }}>
                    {h.is_active ? (
                      <>
                        <button className="btn btn-ghost" onClick={() => handleProvision(h)}>
                          <KeyRound size={14} />
                          <span>Provision Agent</span>
                        </button>
                        <button className="btn btn-ghost" style={{ color: "var(--status-danger)" }} onClick={() => setConfirmHospital(h)}>
                          <Trash2 size={14} />
                          <span>Deactivate</span>
                        </button>
                      </>
                    ) : (
                      <button className="btn btn-ghost" onClick={() => handleReactivate(h.id)}>
                        <RotateCcw size={14} />
                        <span>Reactivate</span>
                      </button>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {confirmHospital && (
        <div className="card" style={{ borderColor: "var(--status-danger)" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--status-danger)", marginBottom: 8 }}>
            <AlertTriangle size={18} />
            <h3 style={{ fontSize: 16, fontWeight: 700 }}>Confirm Hospital Deactivation</h3>
          </div>
          <p style={{ fontSize: 13.5, marginBottom: 10 }}>
            You are about to deactivate <strong>{confirmHospital.name}</strong> ({confirmHospital.code}).
            All associated agent credentials will be revoked, while historical experiment records and audit logs will be preserved.
          </p>
          <div style={{ display: "flex", gap: 10 }}>
            <button className="btn btn-primary" style={{ background: "var(--status-danger)" }} onClick={handleDeactivate}>
              Confirm Deactivate
            </button>
            <button className="btn btn-ghost" onClick={() => setConfirmHospital(null)}>
              Cancel
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
