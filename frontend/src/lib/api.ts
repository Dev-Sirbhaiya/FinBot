/**
 * MAIS API Client - Typed API calls to the FastAPI backend.
 */

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "/api/v1";

async function fetchJSON<T>(url: string, options?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {};
  // Only set Content-Type for requests with a body
  if (options?.body) {
    headers["Content-Type"] = "application/json";
  }

  const res = await fetch(`${API_BASE}${url}`, {
    headers,
    ...options,
  });

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `API error: ${res.status}`);
  }

  return res.json();
}

// Analysis
export async function startAnalysis(params: {
  ticker: string;
  depth?: string;
  enable_ml?: boolean;
  enable_rl_validation?: boolean;
  agents?: string[];
}) {
  return fetchJSON<{
    task_id: string;
    ticker: string;
    status: string;
    websocket_url: string;
    created_at: string;
  }>("/analyze", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export async function getAnalysis(taskId: string) {
  return fetchJSON<Record<string, unknown>>(`/analyze/${taskId}`);
}

export async function getFullAnalysis(taskId: string) {
  return fetchJSON<FullAnalysisResponse>(`/analyze/${taskId}/full`);
}

export async function getAnalysisMemo(taskId: string) {
  return fetchJSON<Record<string, unknown>>(`/analyze/${taskId}/memo`);
}

export async function downloadAnalysisPDF(taskId: string) {
  const res = await fetch(`${API_BASE}/analyze/${taskId}/pdf`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || `PDF download failed: ${res.status}`);
  }
  return res.blob();
}

// Agents
export async function listAgents() {
  return fetchJSON<{ agents: AgentInfo[] }>("/agents");
}

export async function runSingleAgent(agentName: string, ticker: string) {
  return fetchJSON<Record<string, unknown>>(`/agents/${agentName}/analyze`, {
    method: "POST",
    body: JSON.stringify({ ticker }),
  });
}

// Debate
export async function getDebateLog(taskId: string) {
  return fetchJSON<Record<string, unknown>>(`/debate/${taskId}/log`);
}

// Predictions
export async function getPrediction(ticker: string) {
  return fetchJSON<Record<string, unknown>>("/predict", {
    method: "POST",
    body: JSON.stringify({ ticker }),
  });
}

export async function getPredictionBreakdown(taskId: string) {
  return fetchJSON<Record<string, unknown>>(`/predict/${taskId}/models`);
}

// Trading
export async function runPaperTrade(params: {
  ticker: string;
  recommendation: string;
  confidence?: number;
}) {
  return fetchJSON<Record<string, unknown>>("/paper-trade/simulate", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export async function getTradeLog(taskId: string) {
  return fetchJSON<Record<string, unknown>>(`/validate/${taskId}/trades`);
}

// Config
export async function getDataSources() {
  return fetchJSON<{ sources: DataSourceInfo[] }>("/config/data-sources");
}

export async function toggleDataSource(name: string, enabled: boolean) {
  return fetchJSON<Record<string, unknown>>(`/config/data-sources/${name}`, {
    method: "PUT",
    body: JSON.stringify({ enabled }),
  });
}

export async function getLLMStatus() {
  return fetchJSON<Record<string, unknown>>("/config/llm-status");
}

// Training & Simulation
export async function trainMLModels(ticker: string, days?: number) {
  return fetchJSON<TrainingJobResponse>(`/training/ml/${ticker}?days=${days || 730}`, {
    method: "POST",
  });
}

export async function trainRLModel(ticker: string, timesteps?: number) {
  return fetchJSON<TrainingJobResponse>(`/training/rl/${ticker}?timesteps=${timesteps || 50000}`, {
    method: "POST",
  });
}

export async function getTrainingStatus(jobId: string) {
  return fetchJSON<TrainingJobResponse>(`/training/status/${jobId}`);
}

export async function listTrainingJobs(ticker?: string) {
  const params = ticker ? `?ticker=${ticker}` : "";
  return fetchJSON<{ jobs: TrainingJobResponse[]; total: number }>(`/training/jobs${params}`);
}

export async function runSimulation(ticker: string, days?: number, horizon?: number) {
  const params = new URLSearchParams();
  if (days) params.set("days", String(days));
  if (horizon) params.set("horizon", String(horizon));
  return fetchJSON<TrainingJobResponse>(`/training/simulate/${ticker}?${params}`, {
    method: "POST",
  });
}

export async function getLatestSimulation(ticker: string) {
  return fetchJSON<SimulationResult>(`/training/simulate/${ticker}/latest`);
}

export async function listSimulations(ticker?: string) {
  const params = ticker ? `?ticker=${ticker}` : "";
  return fetchJSON<{ simulations: SimulationSummary[] }>(`/training/simulations${params}`);
}

export async function listModels() {
  return fetchJSON<{ models: ModelInfo[]; total: number }>("/training/models");
}

export async function getTickerModels(ticker: string) {
  return fetchJSON<{ ticker: string; models: ModelInfo[]; total: number }>(`/training/models/${ticker}`);
}

export async function getWeights(ticker?: string) {
  if (ticker) {
    return fetchJSON<WeightState>(`/training/weights/${ticker}`);
  }
  return fetchJSON<{ weights: WeightState[] }>("/training/weights");
}

export async function getAccuracyStats(ticker?: string, lastN?: number) {
  const params = new URLSearchParams();
  if (ticker) params.set("ticker", ticker);
  if (lastN) params.set("last_n", String(lastN));
  return fetchJSON<AccuracyStats>(`/training/accuracy?${params}`);
}

// Types
export interface AgentInfo {
  name: string;
  display_name: string;
  description: string;
  tools: string[];
}

export interface DataSourceInfo {
  name: string;
  category: string;
  enabled: boolean;
  requires_key: boolean;
  has_key: boolean;
  priority: number;
  rate_limit?: string;
}

// ── Full analysis types ──────────────────────────────────────────

export interface AgentEvidence {
  description: string;
  data_point?: string;
  source?: string;
  confidence: number;
}

export interface AgentAnalysisDetail {
  agent_name: string;
  stance: string;
  confidence: number;
  reasoning: string;
  key_findings: string[];
  evidence: AgentEvidence[];
  execution_time_seconds: number;
  llm_provider_used: string;
}

export interface ModelPredictionDetail {
  model_name: string;
  direction: string;
  magnitude: number;
  confidence: number;
}

export interface MLPredictionDetail {
  ensemble_direction: string;
  ensemble_magnitude: number;
  ensemble_confidence: number;
  prediction_horizon_days: number;
  prediction_std: number;
  model_predictions: ModelPredictionDetail[];
  model_weights: Record<string, number>;
  explanation: Record<string, unknown> | null;
}

export interface TradeLogEntry {
  step: number;
  action: number;
  confidence: number;
  price: number;
  position: number;
  portfolio_value: number;
  daily_return: number;
}

export interface RLValidationDetail {
  validation_passed: boolean;
  agreement_score: number;
  rl_total_return: number;
  rl_sharpe_ratio: number | null;
  rl_max_drawdown: number;
  rl_avg_position: number;
  reason: string;
  trade_log: TradeLogEntry[];
  paper_portfolio_summary: Record<string, unknown> | null;
}

export interface DebateRoundDetail {
  round_number: number;
  round_type: string;
  entries: Record<string, unknown>[];
}

export interface DebateDetail {
  total_rounds: number;
  rounds: DebateRoundDetail[];
  consensus: {
    recommendation: string;
    confidence: number;
    vote_breakdown: Record<string, number>;
    dissenting_views: Record<string, unknown>[];
    key_arguments_for: string[];
    key_arguments_against: string[];
  };
  agent_final_positions: Record<string, Record<string, unknown>>;
}

export interface BlendingDetails {
  recommendation: string;
  confidence: number;
  blended_score: number;
  debate_signal: number;
  ml_signal: number;
  rl_signal: number;
  weights: { debate: number; ml: number; rl: number };
  debate_recommendation: string;
  debate_confidence: number;
  debate_margin: number;
  ml_direction: string | null;
  ml_confidence: number;
  rl_validation_passed: boolean | null;
  rl_total_return: number | null;
  guards_applied: {
    margin_too_low: boolean;
    rl_vetoed: boolean;
    risk_vetoed: boolean;
  };
}

export interface PaperPortfolioSummary {
  portfolio_value: number;
  cash: number;
  total_return_pct: number;
  open_positions: number;
  total_trades: number;
  winning_trades: number;
  win_rate: number;
  avg_pnl_pct: number;
  max_drawdown_pct: number;
  total_fees_paid: number;
  commission_rate: number;
  slippage_rate: number;
}

export interface FullAnalysisResponse {
  task_id: string;
  ticker: string;
  status: string;
  recommendation: string | null;
  confidence: number | null;
  total_execution_time_seconds: number | null;
  blending_details: BlendingDetails | null;
  agent_analyses: AgentAnalysisDetail[];
  debate: DebateDetail | null;
  ml_prediction: MLPredictionDetail | null;
  rl_validation: RLValidationDetail | null;
  paper_portfolio: PaperPortfolioSummary | null;
}

// ── Training & Simulation types ─────────────────────────────────

export interface TrainingJobResponse {
  job_id: string;
  ticker: string;
  type: string;
  status: string;
  progress?: number;
  error?: string | null;
  results?: Record<string, unknown>;
  message?: string;
}

export interface SimulationStep {
  date: string;
  price: number;
  predicted_direction: string;
  actual_direction: string;
  recommendation: string;
  confidence: number;
  position: string;
  position_return_pct: number;
  cumulative_return_pct: number;
  was_correct: boolean;
}

export interface SimulationResult {
  ticker: string;
  start_date: string;
  end_date: string;
  total_steps: number;
  total_predictions: number;
  correct_predictions: number;
  accuracy: number;
  total_return_pct: number;
  annualized_return_pct: number;
  sharpe_ratio: number;
  max_drawdown_pct: number;
  win_rate: number;
  avg_win_pct: number;
  avg_loss_pct: number;
  profit_factor: number;
  model_weights: Record<string, number>;
  steps: SimulationStep[];
  errors: string[];
  completed_at: string | null;
}

export interface SimulationSummary {
  ticker: string;
  start_date: string;
  end_date: string;
  accuracy: number;
  total_return_pct: number;
  sharpe_ratio: number;
  completed_at: string | null;
}

export interface ModelInfo {
  model_id: string;
  model_name: string;
  model_type: string;
  version: string;
  ticker: string | null;
  trained_at: string;
  training_samples: number;
  validation_metrics: Record<string, number>;
  is_active: boolean;
}

export interface WeightState {
  ticker: string;
  weights: { debate: number; ml: number; rl: number };
  signal_accuracy: { debate: number; ml: number; rl: number };
  total_observations: number;
  last_updated: string | null;
  message?: string;
}

export interface AccuracyStats {
  total: number;
  correct?: number;
  accuracy: number;
  by_recommendation?: Record<string, { total: number; correct: number; accuracy: number }>;
  avg_confidence?: number;
  avg_return_pct?: number;
  message?: string;
}

// ── Risk Governance types ───────────────────────────────────────

export interface RiskAlert {
  ticker: string;
  metric: string;
  value: number;
  threshold: number;
  severity: string;
  message: string;
  timestamp: string;
}

export interface RiskProfile {
  ticker: string;
  var_95: number;
  var_99: number;
  cvar: number;
  daily_volatility: number;
  annualized_volatility: number;
  volatility_regime: string;
  volatility_trend: string;
  current_drawdown: number;
  max_drawdown: number;
  from_52w_high: number;
  beta: number;
  correlation: number;
  alpha: number;
  risk_score: number;
  risk_rating: string;
  alerts: RiskAlert[];
  computed_at: string;
  errors: string[];
}

export interface PortfolioRisk {
  tickers: string[];
  profiles: RiskProfile[];
  portfolio_summary: {
    avg_var_95: number;
    max_var_95: number;
    avg_volatility: number;
    avg_beta: number;
    worst_max_drawdown: number;
    avg_risk_score: number;
    portfolio_risk_rating: string;
    total_alerts: number;
  };
  computed_at: string;
}

export interface RiskLimit {
  metric: string;
  threshold: number;
  direction: string;
  severity: string;
  description: string;
}

export interface StressScenario {
  id: string;
  name: string;
  description: string;
  shock_pct: number;
  duration_days: number;
  volatility_multiplier: number;
  recovery_pct: number;
  recovery_days: number;
  shock_profile: string;
}

export interface StressTestResult {
  ticker: string;
  scenario_name: string;
  scenario: Record<string, unknown>;
  pre_stress_price: number;
  post_stress_price: number;
  max_drawdown_pct: number;
  final_return_pct: number;
  stressed_var_95: number;
  stressed_volatility: number;
  stressed_sharpe: number;
  days_to_recover: number;
  recovery_pct: number;
  recommendation_before: string;
  recommendation_after: string;
  confidence_before: number;
  confidence_after: number;
  risk_rating: string;
  risk_score: number;
  price_path: number[];
  date_labels: string[];
  computed_at: string;
  errors: string[];
}

export interface AuditEntry {
  audit_id: string;
  timestamp: string;
  event_type: string;
  task_id: string | null;
  ticker: string | null;
  component: string;
  version: string | null;
  action: string;
  input_summary: Record<string, unknown> | null;
  output_summary: Record<string, unknown> | null;
  checksum: string | null;
  parent_audit_id: string | null;
  metadata: Record<string, unknown>;
}

export interface AuditStats {
  total_entries: number;
  by_event_type: Record<string, number>;
  by_component: Record<string, number>;
  by_ticker: Record<string, number>;
}

export interface PredictionExplanation {
  ticker: string;
  direction: string;
  confidence: number;
  top_features: Record<string, number>;
  model_contributions: Record<string, { direction: string; confidence: number; weight: number }>;
  narrative: string;
  factors_for: string[];
  factors_against: string[];
}

// ── Risk Governance API functions ───────────────────────────────

export async function getRiskProfile(ticker: string) {
  return fetchJSON<RiskProfile>(`/governance/risk/${ticker}`);
}

export async function getPortfolioRisk(tickers: string[]) {
  return fetchJSON<PortfolioRisk>("/governance/risk/portfolio", {
    method: "POST",
    body: JSON.stringify(tickers),
  });
}

export async function getRiskLimits() {
  return fetchJSON<{ limits: RiskLimit[] }>("/governance/risk/limits");
}

export async function setRiskLimit(params: {
  metric: string;
  threshold: number;
  direction?: string;
  severity?: string;
  description?: string;
}) {
  const qs = new URLSearchParams({
    metric: params.metric,
    threshold: String(params.threshold),
    direction: params.direction || "above",
    severity: params.severity || "warning",
    description: params.description || "",
  });
  return fetchJSON<{ status: string; limit: RiskLimit }>(
    `/governance/risk/limits?${qs}`,
    { method: "PUT" }
  );
}

export async function getRiskAlerts(ticker?: string, severity?: string) {
  const qs = new URLSearchParams();
  if (ticker) qs.set("ticker", ticker);
  if (severity) qs.set("severity", severity);
  return fetchJSON<{ alerts: RiskAlert[]; total: number }>(`/governance/alerts?${qs}`);
}

export async function clearRiskAlerts(ticker?: string) {
  const qs = ticker ? `?ticker=${ticker}` : "";
  return fetchJSON<{ status: string }>(`/governance/alerts${qs}`, { method: "DELETE" });
}

// Stress Testing
export async function listStressScenarios() {
  return fetchJSON<{ scenarios: StressScenario[] }>("/governance/stress/scenarios");
}

export async function runStressTest(
  ticker: string,
  scenarioId: string = "market_crash",
  customShockPct?: number,
  customDurationDays?: number,
) {
  const qs = new URLSearchParams({ scenario_id: scenarioId });
  if (customShockPct !== undefined) qs.set("custom_shock_pct", String(customShockPct));
  if (customDurationDays !== undefined) qs.set("custom_duration_days", String(customDurationDays));
  return fetchJSON<StressTestResult>(`/governance/stress/${ticker}?${qs}`, { method: "POST" });
}

export async function runAllStressTests(ticker: string) {
  return fetchJSON<{ ticker: string; results: StressTestResult[]; total: number }>(
    `/governance/stress/${ticker}/all`,
    { method: "POST" }
  );
}

export async function getLatestStressResults(ticker: string) {
  return fetchJSON<{ ticker: string; results: StressTestResult[]; total: number }>(
    `/governance/stress/${ticker}/latest`
  );
}

// Audit Trail
export async function getAuditEntries(params?: {
  task_id?: string;
  ticker?: string;
  event_type?: string;
  limit?: number;
}) {
  const qs = new URLSearchParams();
  if (params?.task_id) qs.set("task_id", params.task_id);
  if (params?.ticker) qs.set("ticker", params.ticker);
  if (params?.event_type) qs.set("event_type", params.event_type);
  if (params?.limit) qs.set("limit", String(params.limit));
  return fetchJSON<{ entries: AuditEntry[]; total: number }>(`/governance/audit/entries?${qs}`);
}

export async function getAuditEntry(auditId: string) {
  return fetchJSON<AuditEntry>(`/governance/audit/entry/${auditId}`);
}

export async function verifyAuditEntry(auditId: string) {
  return fetchJSON<{ audit_id: string; integrity_valid: boolean; checksum: string }>(
    `/governance/audit/verify/${auditId}`
  );
}

export async function getAuditStats() {
  return fetchJSON<AuditStats>("/governance/audit/stats");
}

// Explainability
export async function explainPrediction(ticker: string) {
  return fetchJSON<PredictionExplanation>(`/governance/explain/${ticker}`, { method: "POST" });
}

export async function getFeatureLabels() {
  return fetchJSON<{ features: Record<string, string> }>("/governance/explain/features");
}

// ── Reports types ───────────────────────────────────────────────

export interface ReportChartData {
  chart_type: string;
  title: string;
  description: string;
  image_base64: string;
  format: string;
  width: number;
  height: number;
}

export interface ReportCounterfactual {
  scenario_name: string;
  condition: string;
  original_action: string;
  changed_action: string;
  action_changed: boolean;
  confidence_delta: number;
  explanation: string;
  risk_impact: string;
}

export interface ReportMarketData {
  ticker: string;
  current_price: number;
  high_52w: number;
  low_52w: number;
  prices_60d: number[];
  dates_60d: string[];
  daily_returns_60d: number[];
}

export interface ReportAgentOutput {
  agent_name: string;
  display_name: string;
  stance: string;
  confidence: number;
  reasoning: string;
  key_findings: string[];
}

export interface ReportMLPrediction {
  ensemble_direction: string;
  ensemble_magnitude: number;
  ensemble_confidence: number;
  prediction_horizon_days: number;
  model_predictions: { name: string; model_name: string; direction: string; magnitude: number; confidence: number }[];
  model_weights: Record<string, number>;
  model_versions?: Record<string, string>;
}

export interface ReportRLValidation {
  validation_passed: boolean;
  agreement_score: number;
  rl_total_return: number;
  rl_sharpe_ratio: number | null;
  rl_max_drawdown: number;
  reason: string;
}

export interface ReportRiskMetrics {
  var_95_pct: number;
  var_99_pct: number;
  cvar_pct: number;
  annualized_volatility_pct: number;
  volatility_regime: string;
  current_drawdown_pct: number;
  max_drawdown_pct: number;
  beta: number;
  overall_risk_level: string;
  risk_score: number;
}

export interface ReportBlending {
  recommendation: string;
  confidence: number;
  blended_score: number;
  weights: Record<string, number>;
  debate_signal: number;
  ml_signal: number;
  rl_signal: number;
  guards_applied: Record<string, boolean>;
}

export interface ReportPortfolio {
  portfolio_value: number;
  cash: number;
  total_return_pct: number;
  open_positions: number;
  total_trades: number;
  win_rate: number;
  max_drawdown_pct: number;
}

export interface DecisionReport {
  report_id: string;
  ticker: string;
  task_id: string | null;
  mode: string;
  generated_at: string | null;
  action: string;
  confidence: number;
  confidence_label: string;
  strength: string;
  rationale: string;
  regime_context: string;
  top_signals: string[];
  paper_pnl_pct: number;
  paper_max_drawdown_pct: number;
  paper_sharpe_proxy: number | null;
  paper_turnover: number;
  transaction_costs_pct: number;
  data_window_start: string | null;
  data_window_end: string | null;
  checksum: string | null;
  market_data?: ReportMarketData;
  agent_outputs?: ReportAgentOutput[];
  ml_prediction?: ReportMLPrediction;
  rl_validation?: ReportRLValidation;
  risk_metrics?: ReportRiskMetrics;
  blending?: ReportBlending;
  portfolio?: ReportPortfolio;
  charts: ReportChartData[];
  counterfactuals: ReportCounterfactual[];
  model_versions?: Record<string, string>;
}

export interface ReportListEntry {
  report_id: string;
  ticker: string;
  action: string;
  confidence: number;
  mode: string;
  generated_at: string;
  checksum: string | null;
}

// ── Reports API functions ───────────────────────────────────────

export async function generateFreshReport(ticker: string) {
  return fetchJSON<DecisionReport>(`/reports/generate/${ticker}`, { method: "POST" });
}

export async function generateReportFromTask(taskId: string) {
  return fetchJSON<DecisionReport>(`/reports/generate-from-task/${taskId}`, { method: "POST" });
}

export async function listReports(ticker?: string, limit?: number) {
  const qs = new URLSearchParams();
  if (ticker) qs.set("ticker", ticker);
  if (limit) qs.set("limit", String(limit));
  return fetchJSON<{ reports: ReportListEntry[]; total: number }>(`/reports?${qs}`);
}

export async function getReport(reportId: string) {
  return fetchJSON<DecisionReport>(`/reports/${reportId}`);
}

export async function getReportSummary(reportId: string) {
  return fetchJSON<DecisionReport>(`/reports/${reportId}/summary`);
}

export async function getReportCharts(reportId: string) {
  return fetchJSON<{ report_id: string; ticker: string; charts: ReportChartData[] }>(
    `/reports/${reportId}/charts`
  );
}

export async function getReportChart(reportId: string, chartType: string) {
  return fetchJSON<ReportChartData>(`/reports/${reportId}/charts/${chartType}`);
}

export async function getReportCounterfactuals(reportId: string) {
  return fetchJSON<{
    report_id: string;
    ticker: string;
    action: string;
    counterfactuals: ReportCounterfactual[];
  }>(`/reports/${reportId}/counterfactuals`);
}

export async function verifyReportIntegrity(reportId: string) {
  return fetchJSON<{ report_id: string; integrity_valid: boolean; verification: string }>(
    `/reports/${reportId}/verify`
  );
}
