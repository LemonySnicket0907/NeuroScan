import React from "react";
import { Link, useLocation } from "react-router-dom";
import { Menu, X } from "lucide-react";
import type { UserProfile } from "../types";
import { NeuroScanLogo } from "./NeuroScanLogo";

interface Props {
  user: UserProfile | null;
  onLogout: () => void;
  children: React.ReactNode;
}

export const Layout: React.FC<Props> = ({ user, onLogout, children }) => {
  const location = useLocation();
  const [mobileOpen, setMobileOpen] = React.useState(false);

  const navItems = [
    { to: "/", label: "Overview" },
    { to: "/dashboard", label: "Dashboard" },
    { to: "/upload", label: "Upload MRI" },
    { to: "/history", label: "History" },
    { to: "/model-info", label: "Models" },
    { to: "/project-info", label: "Project Info" },
  ];
  if (user?.role === "admin") {
    navItems.push({ to: "/admin", label: "Admin" });
  }

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <div className="bg-slate-900 text-slate-200 text-xs py-1.5 px-4 text-center border-b border-slate-800">
        Educational &amp; research prototype · Brain MRI Tumour Classification (Glioma · Meningioma · Pituitary · No Tumour) · Not a medical diagnosis
      </div>

      <header className="bg-white border-b border-slate-200">
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <Link
            to="/"
            className="inline-flex items-center gap-2 font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            <NeuroScanLogo className="w-7 h-7 md:w-[30px] md:h-[30px] shrink-0" />
            <span>NeuroScan AI</span>
          </Link>

          <nav className="hidden md:flex items-center gap-5 text-sm font-medium">
            {navItems.map((n) => {
              const active = location.pathname === n.to;
              return (
                <Link
                  key={n.to}
                  to={n.to}
                  className={`whitespace-nowrap shrink-0 py-1 transition-colors border-b-2 ${
                    active
                      ? "text-teal-700 border-teal-600"
                      : "text-slate-600 border-transparent hover:text-slate-900 hover:border-slate-300"
                  }`}
                >
                  {n.label}
                </Link>
              );
            })}
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            {user ? (
              <div className="flex items-center gap-3">
                <span className="hidden lg:inline text-xs text-slate-500 whitespace-nowrap">
                  {user.full_name} · {user.role === "admin" ? "Administrator" : "Researcher"}
                </span>
                <button
                  onClick={onLogout}
                  className="px-4 py-2 text-xs font-medium rounded-lg border border-slate-300 text-slate-700 hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
                >
                  Sign Out
                </button>
              </div>
            ) : (
              <Link
                to="/auth"
                className="px-4 py-2 text-xs font-medium rounded-lg bg-teal-600 text-white hover:bg-teal-700 transition-colors whitespace-nowrap shrink-0"
              >
                Sign In
              </Link>
            )}
            <button
              onClick={() => setMobileOpen((o) => !o)}
              aria-label="Toggle navigation"
              className="md:hidden p-2 rounded-lg border border-slate-200 text-slate-700"
            >
              {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </div>

        {mobileOpen && (
          <div className="md:hidden border-t border-slate-200 bg-white px-6 py-3 space-y-1">
            {navItems.map((n) => (
              <Link
                key={n.to}
                to={n.to}
                onClick={() => setMobileOpen(false)}
                className="block py-2 text-sm font-medium text-slate-700 hover:text-teal-700"
              >
                {n.label}
              </Link>
            ))}
            <Link
              to="/about"
              onClick={() => setMobileOpen(false)}
              className="block py-2 text-sm font-medium text-slate-700 hover:text-teal-700"
            >
              About &amp; Disclaimer
            </Link>
          </div>
        )}
      </header>

      <main className="flex-1 max-w-7xl w-full mx-auto px-6 py-8">{children}</main>

      <footer className="border-t border-slate-200 bg-white text-slate-500 text-xs py-6 px-6 mt-12">
        <div className="max-w-7xl mx-auto flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3">
          <span>NeuroScan AI · Brain MRI Tumour Classification using Deep Learning (Educational Prototype)</span>
          <div className="flex items-center gap-6">
            <Link to="/project-info" className="hover:text-slate-900 transition-colors">
              Project Info
            </Link>
            <Link to="/about" className="hover:text-slate-900 transition-colors">
              Clinical Disclaimer
            </Link>
            <Link to="/model-info" className="hover:text-slate-900 transition-colors">
              Pipeline &amp; Validation
            </Link>
            <Link to="/analysis" className="hover:text-slate-900 transition-colors">
              AI Analysis
            </Link>
          </div>
        </div>
      </footer>
    </div>
  );
};
