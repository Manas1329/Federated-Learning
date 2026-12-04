import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Activity, ArrowRight, LockKeyhole, ShieldCheck } from "lucide-react";
import { useAuth } from "../context/AuthContext";

export default function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError("");
    setSubmitting(true);
    try {
      const user = await login(username.trim(), password);
      navigate(user.role === "admin" ? "/admin/overview" : "/hospital/overview", { replace: true });
    } catch (reason) {
      setError(reason.message || "Authentication failed. Check your credentials and try again.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <main className="login-screen">
      <section className="login-aside">
        <div className="login-brand"><span className="brand-mark"><Activity size={21} /></span><span>FedMed <em>Network</em></span></div>
        <div className="login-message">
          <div className="eyebrow eyebrow-light">PRIVACY-PRESERVING COLLABORATION</div>
          <h1>Better models.<br />Shared responsibly.</h1>
          <p>Coordinate federated learning across healthcare institutions while keeping each hospital's data within its own environment.</p>
        </div>
        <div className="login-assurance">
          <div><ShieldCheck size={17} /><span>Hospital-scoped access</span></div>
          <div><LockKeyhole size={17} /><span>Authenticated sessions</span></div>
        </div>
        <div className="login-aside-footer">Federated healthcare learning platform</div>
      </section>
      <section className="login-main">
        <form className="login-card" onSubmit={handleSubmit}>
          <div className="login-card-heading">
            <div className="eyebrow">WELCOME BACK</div>
            <h2>Sign in to your workspace</h2>
            <p>Use your administrator or hospital account credentials.</p>
          </div>
          {error && <div className="form-error" role="alert">{error}</div>}
          <label className="form-field">
            <span>Username</span>
            <input autoComplete="username" value={username} onChange={(event) => setUsername(event.target.value)} required autoFocus />
          </label>
          <label className="form-field">
            <span>Password</span>
            <input type="password" autoComplete="current-password" value={password} onChange={(event) => setPassword(event.target.value)} required />
          </label>
          <button className="button button-primary login-submit" type="submit" disabled={submitting}>
            {submitting ? "Signing in…" : "Continue"} {!submitting && <ArrowRight size={16} />}
          </button>
          <div className="login-security"><LockKeyhole size={14} /> Your role and data scope come from the server.</div>
        </form>
        <footer className="login-footer">Access is limited to authorized network participants.</footer>
      </section>
    </main>
  );
}
