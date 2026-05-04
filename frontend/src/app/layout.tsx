import type { Metadata } from "next";
import Link from "next/link";
import ErrorBoundary from "@/components/ErrorBoundary";
import "./globals.css";

export const metadata: Metadata = {
  title: "MAIS — Multimodal Agentic Investment System",
  description:
    "AI-powered multi-agent financial analysis with ML predictions, RL validation, and investment analytics",
};

const NAV_LINKS = [
  { href: "/", label: "Home" },
  { href: "/dashboard", label: "Dashboard" },
  { href: "/paper-trading", label: "Paper Trading" },
  { href: "/training", label: "Training" },
  { href: "/risk", label: "Risk" },
  { href: "/reports", label: "Reports" },
  { href: "/settings", label: "Settings" },
];

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body className="min-h-screen antialiased">
        {/* Accent line at the very top */}
        <div className="accent-bar" />

        {/* Navigation */}
        <nav
          style={{
            background: "rgba(5, 12, 26, 0.85)",
            backdropFilter: "blur(16px)",
            WebkitBackdropFilter: "blur(16px)",
            borderBottom: "1px solid #152844",
          }}
          className="sticky top-0 z-50 px-6 py-3 flex items-center justify-between"
        >
          {/* Logo */}
          <Link href="/" className="flex items-center gap-2 group">
            <span
              className="gradient-text text-xl font-bold tracking-tight"
              style={{ letterSpacing: "-0.02em" }}
            >
              MAIS
            </span>
            <span
              className="text-xs font-medium px-2 py-0.5 rounded-full"
              style={{
                background: "rgba(59,130,246,0.12)",
                border: "1px solid rgba(59,130,246,0.2)",
                color: "#60a5fa",
              }}
            >
              v1.0
            </span>
          </Link>

          {/* Nav links */}
          <div className="hidden md:flex items-center gap-1">
            {NAV_LINKS.map(({ href, label }) => (
              <Link key={href} href={href} className="nav-link">
                {label}
              </Link>
            ))}
          </div>

          {/* Status indicator */}
          <div className="flex items-center gap-2 text-xs text-slate-600">
            <span
              className="w-1.5 h-1.5 rounded-full"
              style={{ background: "#22c55e", boxShadow: "0 0 6px #22c55e" }}
            />
            <span>Live</span>
          </div>
        </nav>

        {/* Main content */}
        <main className="max-w-7xl mx-auto px-6 py-8">
          <ErrorBoundary>{children}</ErrorBoundary>
        </main>

        {/* Footer */}
        <footer
          className="mt-16 py-6 text-center text-xs"
          style={{
            borderTop: "1px solid #152844",
            color: "#334155",
          }}
        >
          MAIS · Multimodal Agentic Investment System · For informational purposes only
        </footer>
      </body>
    </html>
  );
}
