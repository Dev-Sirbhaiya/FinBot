"use client";

import { useEffect, useRef } from "react";

type PlotlyData = {
  type?: string;
  x?: (string | number)[];
  y?: (string | number)[];
  values?: number[];
  labels?: string[];
  text?: string[];
  textposition?: string;
  mode?: string;
  name?: string;
  marker?: Record<string, unknown>;
  line?: Record<string, unknown>;
  orientation?: string;
  hovertemplate?: string;
  fill?: string;
  ids?: string[];
  parents?: string[];
  [key: string]: unknown;
};

type PlotlyLayout = {
  title?: string | Record<string, unknown>;
  height?: number;
  paper_bgcolor?: string;
  plot_bgcolor?: string;
  font?: Record<string, unknown>;
  margin?: Record<string, unknown>;
  xaxis?: Record<string, unknown>;
  yaxis?: Record<string, unknown>;
  showlegend?: boolean;
  legend?: Record<string, unknown>;
  colorway?: string[];
  [key: string]: unknown;
};

interface PlotlyChartProps {
  data: PlotlyData[];
  layout?: PlotlyLayout;
  className?: string;
  onHover?: (event: unknown) => void;
}

const DARK_DEFAULTS: PlotlyLayout = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: "#94a3b8", size: 11, family: "Inter, sans-serif" },
  margin: { t: 30, r: 20, b: 40, l: 50 },
  colorway: [
    "#3b82f6", "#22c55e", "#f59e0b", "#ef4444",
    "#8b5cf6", "#06b6d4", "#f97316", "#ec4899",
    "#10b981", "#6366f1",
  ],
  xaxis: {
    gridcolor: "#1e293b",
    linecolor: "#334155",
    tickfont: { color: "#64748b", size: 10 },
    showgrid: true,
    zeroline: false,
  },
  yaxis: {
    gridcolor: "#1e293b",
    linecolor: "#334155",
    tickfont: { color: "#64748b", size: 10 },
    showgrid: true,
    zeroline: false,
  },
  legend: {
    bgcolor: "rgba(0,0,0,0)",
    bordercolor: "#334155",
    font: { color: "#94a3b8", size: 10 },
  },
};

export default function PlotlyChart({
  data,
  layout = {},
  className = "",
  onHover,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const plotRef = useRef<unknown>(null);

  useEffect(() => {
    if (!containerRef.current) return;
    const el = containerRef.current;

    const merged: PlotlyLayout = {
      ...DARK_DEFAULTS,
      ...layout,
      xaxis: { ...DARK_DEFAULTS.xaxis, ...(layout.xaxis || {}) },
      yaxis: { ...DARK_DEFAULTS.yaxis, ...(layout.yaxis || {}) },
      font: { ...DARK_DEFAULTS.font, ...(layout.font || {}) },
      margin: { ...DARK_DEFAULTS.margin, ...(layout.margin || {}) },
    };

    const config = {
      responsive: true,
      displayModeBar: false,
      scrollZoom: false,
    };

    import("plotly.js-basic-dist-min").then((Plotly) => {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      (Plotly as any).newPlot(el, data, merged, config).then((gd: unknown) => {
        plotRef.current = gd;
        if (onHover) {
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          (el as any).on("plotly_hover", onHover);
        }
      });
    });

    return () => {
      import("plotly.js-basic-dist-min").then((Plotly) => {
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        (Plotly as any).purge(el);
      });
    };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data, layout]);

  return <div ref={containerRef} className={`w-full ${className}`} />;
}
