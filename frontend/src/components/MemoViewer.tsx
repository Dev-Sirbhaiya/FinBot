"use client";

import { downloadAnalysisPDF } from "@/lib/api";

interface MemoViewerProps {
  taskId: string;
  memo: Record<string, unknown>;
}

export default function MemoViewer({ taskId, memo }: MemoViewerProps) {
  const exec = memo.executive_summary as Record<string, unknown> | undefined;
  const rec = memo.recommendation as Record<string, unknown> | undefined;

  // Safe accessors with null guards
  const execConfidence = typeof exec?.confidence === "number" ? exec.confidence : null;
  const recAlignment = typeof rec?.component_alignment === "number" ? rec.component_alignment : null;
  const recAgree = typeof rec?.components_agree === "number" ? rec.components_agree : null;
  const recTotal = typeof rec?.total_components === "number" ? rec.total_components : null;

  const handleDownloadPDF = async () => {
    try {
      const blob = await downloadAnalysisPDF(taskId);
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `MAIS_${(exec?.ticker as string) || "memo"}.pdf`;
      a.click();
      window.URL.revokeObjectURL(url);
    } catch (e) {
      alert("PDF download failed. Make sure the backend is running.");
    }
  };

  return (
    <div className="card">
      <div className="flex items-center justify-between mb-4">
        <h3 className="text-lg font-semibold">Investment Memo</h3>
        <button
          onClick={handleDownloadPDF}
          className="px-4 py-2 bg-[var(--accent-blue)] hover:bg-blue-600 rounded-lg text-sm transition-colors"
        >
          Download PDF
        </button>
      </div>

      {exec && (
        <div className="mb-4 p-4 bg-[var(--bg-primary)] rounded-lg">
          <div className="flex items-center justify-between">
            <div>
              <span className="text-sm text-[var(--text-secondary)]">
                Recommendation
              </span>
              <div
                className={`text-3xl font-bold mt-1 ${
                  exec.recommendation === "BUY"
                    ? "text-green-400"
                    : exec.recommendation === "SELL"
                      ? "text-red-400"
                      : "text-yellow-400"
                }`}
              >
                {exec.recommendation as string}
              </div>
            </div>
            <div className="text-right">
              <span className="text-sm text-[var(--text-secondary)]">
                Confidence
              </span>
              <div className="text-3xl font-bold mt-1">
                {execConfidence != null
                  ? `${(execConfidence * 100).toFixed(0)}%`
                  : "N/A"}
              </div>
              {exec?.confidence_label && (
                <span className="text-xs text-[var(--text-secondary)]">
                  {exec.confidence_label as string}
                </span>
              )}
            </div>
          </div>
          {exec.rationale && (
            <p className="text-sm text-[var(--text-secondary)] mt-3">
              {exec.rationale as string}
            </p>
          )}
        </div>
      )}

      {rec && (
        <div className="grid grid-cols-3 gap-4 text-center">
          <div>
            <span className="text-xs text-[var(--text-secondary)]">Strength</span>
            <div className="font-semibold">{(rec.strength as string) ?? "N/A"}</div>
          </div>
          <div>
            <span className="text-xs text-[var(--text-secondary)]">
              Component Alignment
            </span>
            <div className="font-semibold">
              {recAlignment != null
                ? `${(recAlignment * 100).toFixed(0)}%`
                : "N/A"}
            </div>
          </div>
          <div>
            <span className="text-xs text-[var(--text-secondary)]">
              Components Agree
            </span>
            <div className="font-semibold">
              {recAgree != null && recTotal != null
                ? `${recAgree}/${recTotal}`
                : "N/A"}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
