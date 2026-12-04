import { useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  Activity, Cpu, History, LayoutDashboard, Link2, LogOut, Menu, Settings,
  ShieldCheck, Sliders, Terminal, X,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useLiveSocket } from "../hooks/useLiveSocket";
import { Notice, StatusBadge } from "../components/ui";

const HOSPITAL_NAV = [
  { to: "/hospital/overview", label: "Overview", icon: LayoutDashboard },
  { to: "/hospital/connection", label: "Server Connection", icon: Link2 },
  { to: "/hospital/config", label: "My Configuration", icon: Sliders },
  { to: "/hospital/terminal", label: "My Training Terminal", icon: Terminal },
  { to: "/hospital/models", label: "My Models & Prediction", icon: Cpu },
  { to: "/hospital/history", label: "My Training History", icon: History },
  { to: "/hospital/trust", label: "My Trust Score", icon: ShieldCheck },
  { to: "/hospital/settings", label: "Settings", icon: Settings },
];

export default function HospitalLayout() {
  const { user, logout, notice, setNotice } = useAuth();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const socket = useLiveSocket(user?.hospital_id ? `/ws/hospital/${user.hospital_id}` : "", Boolean(user?.hospital_id));
  const handleLogout = async () => {
    await logout();
  };
  return (
    <div className="app-shell">
      {sidebarOpen && <button className="sidebar-backdrop" aria-label="Close navigation" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="sidebar-brand">
          <div className="brand-mark brand-mark-hospital"><Activity size={20} /></div>
          <div><div className="sidebar-brand-title">FedMed</div><div className="sidebar-brand-sub">Federated health AI</div></div>
          <button className="mobile-close" aria-label="Close navigation" onClick={() => setSidebarOpen(false)}><X size={18} /></button>
        </div>
        <div className="workspace-label">HOSPITAL WORKSPACE</div>
        <nav className="sidebar-nav">
          {HOSPITAL_NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} onClick={() => setSidebarOpen(false)} className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
              <Icon size={17} /><span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-footer">
          <span className="avatar avatar-hospital">{(user?.hospital_name || user?.full_name || "H").slice(0, 1).toUpperCase()}</span>
          <div className="sidebar-user"><strong>{user?.hospital_name || "Hospital node"}</strong><small>{user?.full_name || user?.username}</small></div>
        </div>
      </aside>
      <div className="main-content">
        <header className="topbar">
          <button className="mobile-menu" aria-label="Open navigation" onClick={() => setSidebarOpen(true)}><Menu size={20} /></button>
          <div className="topbar-context"><span className="topbar-dot topbar-dot-green" /> Private hospital node</div>
          <div className="topbar-actions">
            <StatusBadge value={socket.status === "connected" ? "Live connected" : socket.status} />
            <span className="topbar-user">{user?.hospital_name || user?.full_name}</span>
            <button className="button button-outline button-logout" onClick={handleLogout}><LogOut size={15} /><span>Sign out</span></button>
          </div>
        </header>
        <main className="page-body">
          {notice && <Notice tone="warning">{notice}<button className="notice-dismiss" onClick={() => setNotice("")}>Dismiss</button></Notice>}
          {socket.error && <Notice tone="warning">{socket.error}</Notice>}
          <Outlet />
        </main>
      </div>
    </div>
  );
}
