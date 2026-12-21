import React, { useEffect, useState } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { apiFetch, getToken, setToken } from "./api";
import { Layout } from "./components/Layout";
import { AdminTrainingPage, ModelInfoPage } from "./pages/AdminModelPages";
import { AboutDisclaimerPage, AuthPage, HomePage, ProjectInfoPage } from "./pages/PublicPages";
import {
  AnalysisPage,
  DashboardPage,
  HistoryPage,
  ResultsPage,
  UploadScanPage,
} from "./pages/ScanWorkflowPages";
import type { UserProfile } from "./types";

export default function App() {
  const [user, setUser] = useState<UserProfile | null>(null);
  const [checked, setChecked] = useState(false);

  useEffect(() => {
    if (!getToken()) {
      setChecked(true);
      return;
    }
    apiFetch<UserProfile>("/api/auth/me")
      .then(setUser)
      .catch(() => {
        setToken(null);
        setUser(null);
      })
      .finally(() => setChecked(true));
  }, []);

  const logout = () => {
    setToken(null);
    setUser(null);
  };

  if (!checked) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-50 text-sm text-slate-500">
        Loading NeuroScan AI...
      </div>
    );
  }

  const Protected = ({ children }: { children: React.ReactElement }) =>
    user ? children : <Navigate to="/auth" replace />;

  return (
    <BrowserRouter>
      <Layout user={user} onLogout={logout}>
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/auth" element={<AuthPage onAuth={setUser} />} />
          <Route path="/model-info" element={<ModelInfoPage />} />
          <Route path="/project-info" element={<ProjectInfoPage />} />
          <Route path="/about" element={<AboutDisclaimerPage />} />
          <Route
            path="/dashboard"
            element={
              <Protected>
                <DashboardPage />
              </Protected>
            }
          />
          <Route
            path="/upload"
            element={
              <Protected>
                <UploadScanPage />
              </Protected>
            }
          />
          <Route
            path="/analysis"
            element={
              <Protected>
                <AnalysisPage />
              </Protected>
            }
          />
          <Route
            path="/results"
            element={
              <Protected>
                <ResultsPage />
              </Protected>
            }
          />
          <Route
            path="/history"
            element={
              <Protected>
                <HistoryPage />
              </Protected>
            }
          />
          <Route
            path="/admin"
            element={user?.role === "admin" ? <AdminTrainingPage /> : <Navigate to="/" replace />}
          />
        </Routes>
      </Layout>
    </BrowserRouter>
  );
}
