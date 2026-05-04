"use client";

interface MetricCardProps {
  label: string;
  value: string | number;
  subvalue?: string;
  trend?: "up" | "down" | "neutral";
  color?: "green" | "red" | "blue" | "yellow" | "gray";
  icon?: string;
  description?: string;
}

export default function MetricCard({
  label,
  value,
  subvalue,
  trend,
  color = "gray",
  icon,
  description,
}: MetricCardProps) {
  const colorMap = {
    green: "text-emerald-400",
    red: "text-red-400",
    blue: "text-blue-400",
    yellow: "text-yellow-400",
    gray: "text-slate-100",
  };

  const trendIcon =
    trend === "up" ? "▲" : trend === "down" ? "▼" : "";
  const trendColor =
    trend === "up" ? "text-emerald-400" : trend === "down" ? "text-red-400" : "";

  return (
    <div className="metric-card group">
      <div className="flex items-start justify-between mb-2">
        <p className="text-xs text-slate-500 font-medium uppercase tracking-wider">
          {label}
        </p>
        {icon && (
          <span className="text-lg opacity-60 group-hover:opacity-100 transition-opacity">
            {icon}
          </span>
        )}
      </div>
      <div className="flex items-end gap-2">
        <span className={`text-2xl font-bold font-mono ${colorMap[color]}`}>
          {value}
        </span>
        {trendIcon && (
          <span className={`text-sm font-medium mb-0.5 ${trendColor}`}>
            {trendIcon}
          </span>
        )}
      </div>
      {subvalue && (
        <p className="text-xs text-slate-500 mt-1">{subvalue}</p>
      )}
      {description && (
        <p className="text-xs text-slate-600 mt-1 leading-tight">{description}</p>
      )}
    </div>
  );
}
