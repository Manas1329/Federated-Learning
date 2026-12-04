import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AuthProvider, useAuth } from "./context/AuthContext";
import ProtectedRoute from "./components/ProtectedRoute";
import AdminLayout from "./layouts/AdminLayout";
import HospitalLayout from "./layouts/HospitalLayout";
import LoginPage from "./pages/LoginPage";
import {
  AdminExperimentHistoryPage, AdminHospitalsPage, AdminLobbyPage, AdminModelStudioPage,
  AdminOverviewPage, AdminSettingsPage, AdminTrainingConfigPage, AdminTrainingTerminalPage,
  AdminTrustPage,
} from "./pages/AdminPages";
import {
  HospitalConfigurationPage, HospitalConnectionPage, HospitalHistoryPage,
  HospitalModelsPage, HospitalOverviewPage, HospitalSettingsPage, HospitalTerminalPage,
  HospitalTrustPage,
} from "./pages/HospitalPages";

function RootRedirect() {
  const { user, loading } = useAuth();
  if (loading) return <div className="full-page-state">Restoring your secure session…</div>;
  if (!user) return <Navigate to="/login" replace />;
  return <Navigate to={user.role === "admin" ? "/admin/overview" : "/hospital/overview"} replace />;
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route path="/" element={<RootRedirect />} />
          <Route path="/admin" element={<ProtectedRoute allowedRole="admin"><AdminLayout /></ProtectedRoute>}>
            <Route index element={<Navigate to="overview" replace />} />
            <Route path="overview" element={<AdminOverviewPage />} />
            <Route path="lobby" element={<AdminLobbyPage />} />
            <Route path="config" element={<AdminTrainingConfigPage />} />
            <Route path="terminal" element={<AdminTrainingTerminalPage />} />
            <Route path="experiments" element={<AdminExperimentHistoryPage />} />
            <Route path="models" element={<AdminModelStudioPage />} />
            <Route path="trust" element={<AdminTrustPage />} />
            <Route path="hospitals" element={<AdminHospitalsPage />} />
            <Route path="settings" element={<AdminSettingsPage />} />
          </Route>
          <Route path="/hospital" element={<ProtectedRoute allowedRole="hospital"><HospitalLayout /></ProtectedRoute>}>
            <Route index element={<Navigate to="overview" replace />} />
            <Route path="overview" element={<HospitalOverviewPage />} />
            <Route path="connection" element={<HospitalConnectionPage />} />
            <Route path="config" element={<HospitalConfigurationPage />} />
            <Route path="terminal" element={<HospitalTerminalPage />} />
            <Route path="models" element={<HospitalModelsPage />} />
            <Route path="history" element={<HospitalHistoryPage />} />
            <Route path="trust" element={<HospitalTrustPage />} />
            <Route path="settings" element={<HospitalSettingsPage />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  );
}
