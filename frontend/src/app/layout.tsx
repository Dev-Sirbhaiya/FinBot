import type { Metadata } from "next";
import Link from "next/link";
import ErrorBoundary from "@/components/ErrorBoundary";
import "./globals.css";

export const metadata: Metadata = {
  title: "MAIS - Multimodal Agentic Investment System",
  description:
    "AI-powered multi-agent financial analysis with ML predictions and RL validation",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">
        <nav className="border-b border-[var(--border-color)] px-6 py-3 flex items-center justify-between">
          <Link href="/" className="text-xl font-bold tracking-tight">
            <span className="text-[var(--accent-blue)]">MAIS</span>
            <span className="text-[var(--text-secondary)] text-sm ml-2 font-normal">
              Multimodal Agentic Investment System
            </span>
          </Link>
          <div className="flex items-center gap-4 text-sm text-[var(--text-secondary)]">
            <Link href="/" className="hover:text-white transition-colors">
              Home
            </Link>
            <Link
              href="/paper-trading"
              className="hover:text-white transition-colors"
            >
              Paper Trading
            </Link>
            <Link
              href="/training"
              className="hover:text-white transition-colors"
            >
              Training
            </Link>
            <Link
              href="/risk"
              className="hover:text-white transition-colors"
            >
              Risk
            </Link>
            <Link
              href="/reports"
              className="hover:text-white transition-colors"
            >
              Reports
            </Link>
            <Link href="/settings" className="hover:text-white transition-colors">
              Settings
            </Link>
          </div>
        </nav>
        <main className="max-w-7xl mx-auto px-6 py-8">
          <ErrorBoundary>{children}</ErrorBoundary>
        </main>
      </body>
    </html>
  );
}
