import { useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  Activity, Building2, Cpu, History, LayoutDashboard, LogOut, Menu, Settings,
  ShieldAlert, Sliders, Terminal, Users, X,
} from "lucide-react";
import { useAuth } from "../context/AuthContext";
import { useLiveSocket } from "../hooks/useLiveSocket";
import { Notice, StatusBadge } from "../components/ui";

const ADMIN_NAV = [
  { to: "/admin/overview", label: "Overview", icon: LayoutDashboard },
  { to: "/admin/lobby", label: "Hospital Client Lobby", icon: Users },
  { to: "/admin/config", label: "Training Configuration", icon: Sliders },
  { to: "/admin/terminal", label: "Live Training Terminal", icon: Terminal },
  { to: "/admin/experiments", label: "Experiment History", icon: History },
  { to: "/admin/models", label: "Model Studio", icon: Cpu },
  { to: "/admin/trust", label: "Trust & Reputation", icon: ShieldAlert },
  { to: "/admin/hospitals", label: "Hospital Management", icon: Building2 },
  { to: "/admin/settings", label: "System Configuration", icon: Settings },
];

export default function AdminLayout() {
  const { user, logout, notice, setNotice } = useAuth();
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const socket = useLiveSocket("/ws/admin");
  const handleLogout = async () => {
    await logout();
  };
  return (
    <div className="app-shell">
      {sidebarOpen && <button className="sidebar-backdrop" aria-label="Close navigation" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar ${sidebarOpen ? "sidebar-open" : ""}`}>
        <div className="sidebar-brand">
          <div className="brand-mark"><Activity size={20} /></div>
          <div><div className="sidebar-brand-title">FedMed</div><div className="sidebar-brand-sub">Federated health AI</div></div>
          <button className="mobile-close" aria-label="Close navigation" onClick={() => setSidebarOpen(false)}><X size={18} /></button>
        </div>
        <div className="workspace-label">ADMIN WORKSPACE</div>
        <nav className="sidebar-nav">
          {ADMIN_NAV.map(({ to, label, icon: Icon }) => (
            <NavLink key={to} to={to} onClick={() => setSidebarOpen(false)} className={({ isActive }) => `nav-link ${isActive ? "active" : ""}`}>
              <Icon size={17} /><span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-footer">
          <span className="avatar">{(user?.full_name || "A").slice(0, 1).toUpperCase()}</span>
          <div className="sidebar-user"><strong>{user?.full_name || user?.username}</strong><small>Platform administrator</small></div>
        </div>
      </aside>
      <div className="main-content">
        <header className="topbar">
          <button className="mobile-menu" aria-label="Open navigation" onClick={() => setSidebarOpen(true)}><Menu size={20} /></button>
          <div className="topbar-context"><span className="topbar-dot" /> Federated network operations</div>
          <div className="topbar-actions">
            <StatusBadge value={socket.status === "connected" ? "Live connected" : socket.status} />
            <span className="topbar-user">{user?.full_name || user?.username}</span>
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
