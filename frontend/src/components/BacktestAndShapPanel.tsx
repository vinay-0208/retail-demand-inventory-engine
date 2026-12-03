import {
  Bar,
  BarChart,
  CartesianGrid,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Award, CheckCircle2, DollarSign, TrendingDown } from "lucide-react";
import type { BacktestSummaryResponse, ShapFeatureItem } from "../types/inventory";

interface BacktestAndShapPanelProps {
  data: BacktestSummaryResponse;
}

const MODEL_LABELS: Record<string, string> = {
  seasonal_naive: "Seasonal Naive (lag_7)",
  moving_avg_14: "14-Day Moving Average",
  holt_winters: "Holt-Winters (weekly)",
  lightgbm_tweedie: "Global Tweedie LightGBM",
};

function formatCurrencyCompact(value: number): string {
  const abs = Math.abs(value);
  const sign = value < 0 ? "-" : "";
  if (abs >= 1_000_000) {
    return `${sign}$${(abs / 1_000_000).toFixed(2)}M`;
  }
  return `${sign}$${abs.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

interface ShapTooltipProps {
  active?: boolean;
  payload?: Array<{ payload: ShapFeatureItem }>;
}

function ShapTooltip({ active, payload }: ShapTooltipProps) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }
  const item = payload[0].payload;
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3.5 py-2.5 shadow-md text-xs space-y-1">
      <div className="font-semibold text-slate-900 font-numeric">
        #{item.rank} · {item.feature}
      </div>
      <div className="flex items-center justify-between gap-4 text-slate-600">
        <span>Mean |SHAP|</span>
        <span className="font-numeric font-semibold text-indigo-600">
          {item.mean_abs_shap.toFixed(4)}
        </span>
      </div>
      <div className="flex items-center justify-between gap-4 text-slate-600">
        <span>Attribution share</span>
        <span className="font-numeric font-semibold text-slate-900">
          {item.importance_share_pct.toFixed(2)}%
        </span>
      </div>
    </div>
  );
}

export function BacktestAndShapPanel({ data }: BacktestAndShapPanelProps) {
  const { backtest_summary: bt, model_benchmark: bench, shap_summary: shap } = data;
  const topShap = shap.features.slice(0, 10);

  const modelKeys = [
    "seasonal_naive",
    "moving_avg_14",
    "holt_winters",
    "lightgbm_tweedie",
  ];

  return (
    <div className="space-y-6">
      {/* Top 4 Financial Impact Cards */}
      <section aria-label="60-Day Financial Replay KPIs">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3.5">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              60-Day Unseen Holdout Financial Replay
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Realized Corporación Favorita demand ({bt.window_start} to {bt.window_end}) across{" "}
              <span className="font-numeric font-medium text-slate-700">
                {bt.simulated_pairs.toLocaleString()}
              </span>{" "}
              SKU-store pairs
            </p>
          </div>
          <span className="rounded-full border border-slate-200 bg-white px-3 py-1 text-xs font-numeric text-slate-600 shadow-xs">
            ML + OR (α = {(bt.service_level * 100).toFixed(0)}%) vs. Static {bt.static_cover_days}d cover
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
          <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-500">
                Achieved Fill Rate
              </span>
              <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            </div>
            <div className="mt-2 text-2xl font-bold font-numeric text-emerald-600">
              {bt.ml_or_policy.achieved_fill_rate_pct.toFixed(2)}%
            </div>
            <p className="mt-1.5 text-xs text-slate-500 font-numeric">
              Static baseline: {bt.static_baseline.achieved_fill_rate_pct.toFixed(2)}% (+
              {(
                bt.ml_or_policy.achieved_fill_rate_pct -
                bt.static_baseline.achieved_fill_rate_pct
              ).toFixed(2)}{" "}
              pp)
            </p>
          </div>

          <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-500">
                Stockout Days Reduced
              </span>
              <TrendingDown className="h-4 w-4 text-indigo-600" />
            </div>
            <div className="mt-2 text-2xl font-bold font-numeric text-indigo-600">
              -{bt.financial_impact.stockout_day_reduction_pct.toFixed(2)}%
            </div>
            <p className="mt-1.5 text-xs text-slate-500 font-numeric">
              {bt.financial_impact.stockout_days_prevented.toLocaleString()} days prevented (
              {bt.ml_or_policy.stockout_days.toLocaleString()} vs.{" "}
              {bt.static_baseline.stockout_days.toLocaleString()})
            </p>
          </div>

          <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-500">
                Net Working Capital Saved
              </span>
              <DollarSign className="h-4 w-4 text-emerald-600" />
            </div>
            <div className="mt-2 text-2xl font-bold font-numeric text-slate-900">
              $
              {bt.financial_impact.net_working_capital_saved_usd.toLocaleString(
                "en-US",
                {
                  minimumFractionDigits: 2,
                  maximumFractionDigits: 2,
                }
              )}
            </div>
            <p className="mt-1.5 text-xs text-slate-500 font-numeric">
              {formatCurrencyCompact(bt.financial_impact.working_capital_freed_usd)} freed +{" "}
              {formatCurrencyCompact(bt.financial_impact.avoided_lost_margin_usd)} margin
            </p>
          </div>

          <div className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-500">
                Total 60-Day Cost Reduction
              </span>
              <Award className="h-4 w-4 text-amber-600" />
            </div>
            <div className="mt-2 text-2xl font-bold font-numeric text-emerald-600">
              -{formatCurrencyCompact(bt.financial_impact.total_cost_saved_usd)}
            </div>
            <p className="mt-1.5 text-xs text-slate-500 font-numeric">
              -{bt.financial_impact.total_cost_reduction_pct.toFixed(2)}% total cost (
              {formatCurrencyCompact(bt.financial_impact.avoided_spoilage_usd)} spoilage saved)
            </p>
          </div>
        </div>
      </section>

      {/* Bottom 2-Column Analytical Grid */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Left Card: 3-Fold Rolling-Origin Model Benchmark */}
        <section className="xl:col-span-7 rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs flex flex-col">
          <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
            <div>
              <h3
                id="benchmark-table-caption"
                className="text-sm font-semibold text-slate-900"
              >
                3-Fold Rolling-Origin Model Benchmark
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Expanding-window out-of-sample WAPE &amp; MAE (7-day purge gap, train &lt;{" "}
                <span className="font-numeric">{bench.holdout_start_date}</span>)
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs font-numeric">
              <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-0.5 font-semibold text-emerald-700">
                -{bench.wape_reduction_vs_seasonal_naive_pct.toFixed(2)}% vs. Naive
              </span>
              <span className="rounded-full bg-indigo-50 border border-indigo-200 px-2.5 py-0.5 font-semibold text-indigo-700">
                -{bench.wape_reduction_vs_moving_avg_14_pct.toFixed(2)}% vs. MA-14
              </span>
            </div>
          </div>

          <div
            tabIndex={0}
            role="region"
            aria-labelledby="benchmark-table-caption"
            className="table-wrapper rounded-lg border border-slate-200/80"
          >
            <table className="data-table text-xs">
              <caption className="sr-only">
                3-Fold Rolling-Origin Out-of-Sample Model WAPE and MAE Benchmark
              </caption>
              <thead>
                <tr className="text-left text-slate-600">
                  <th
                    scope="col"
                    className="px-4 py-3 font-semibold border-b border-slate-200"
                  >
                    Model
                  </th>
                  <th
                    scope="col"
                    className="px-3.5 py-3 font-semibold text-right border-b border-slate-200"
                  >
                    Mean WAPE
                  </th>
                  <th
                    scope="col"
                    className="px-3.5 py-3 font-semibold text-right border-b border-slate-200"
                  >
                    Mean MAE
                  </th>
                  <th
                    scope="col"
                    className="px-3.5 py-3 font-semibold text-right border-b border-slate-200"
                  >
                    Fast WAPE
                  </th>
                  <th
                    scope="col"
                    className="px-3.5 py-3 font-semibold text-right border-b border-slate-200"
                  >
                    Medium WAPE
                  </th>
                  <th
                    scope="col"
                    className="px-3.5 py-3 font-semibold text-right border-b border-slate-200"
                  >
                    Slow WAPE
                  </th>
                </tr>
              </thead>
              <tbody>
                {modelKeys.map((key) => {
                  const row = bench.summary_by_model[key];
                  if (!row) return null;
                  const isChampion = key === "lightgbm_tweedie";
                  return (
                    <tr
                      key={key}
                      className={
                        isChampion
                          ? "bg-indigo-50/70 font-semibold text-slate-900"
                          : "text-slate-700 hover:bg-slate-50/70"
                      }
                    >
                      <th
                        scope="row"
                        className={`px-4 py-3 text-left border-b border-slate-100 whitespace-nowrap ${
                          isChampion ? "!bg-indigo-50/70 text-indigo-700" : ""
                        }`}
                      >
                        <div className="inline-flex items-center gap-2">
                          <span>{MODEL_LABELS[key] ?? key}</span>
                          {isChampion && (
                            <span className="rounded-md bg-indigo-600 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                              Active
                            </span>
                          )}
                        </div>
                      </th>
                      <td className="px-3.5 py-3 text-right font-numeric border-b border-slate-100">
                        {row.mean_wape.toFixed(4)}
                      </td>
                      <td className="px-3.5 py-3 text-right font-numeric border-b border-slate-100">
                        {row.mean_mae.toFixed(4)}
                      </td>
                      <td className="px-3.5 py-3 text-right font-numeric border-b border-slate-100">
                        {row.by_velocity_tier?.Fast?.mean_wape.toFixed(4) ?? "—"}
                      </td>
                      <td className="px-3.5 py-3 text-right font-numeric border-b border-slate-100">
                        {row.by_velocity_tier?.Medium?.mean_wape.toFixed(4) ?? "—"}
                      </td>
                      <td className="px-3.5 py-3 text-right font-numeric border-b border-slate-100">
                        {row.by_velocity_tier?.Slow?.mean_wape.toFixed(4) ?? "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          <div className="mt-4 grid grid-cols-1 sm:grid-cols-3 gap-2.5 rounded-lg border border-slate-200/60 bg-slate-50/80 p-3 text-xs">
            <div>
              <div className="text-[11px] text-slate-500">Unseen Holdout WAPE</div>
              <div className="mt-0.5 font-numeric font-semibold text-indigo-700">
                {bt.holdout_forecast_accuracy.lgbm_wape.toFixed(4)}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Holdout Naive WAPE</div>
              <div className="mt-0.5 font-numeric font-semibold text-slate-700">
                {bt.holdout_forecast_accuracy.seasonal_naive_wape.toFixed(4)}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-slate-500">Unseen Holdout MAE</div>
              <div className="mt-0.5 font-numeric font-semibold text-slate-900">
                {bt.holdout_forecast_accuracy.lgbm_mae.toFixed(4)} units
              </div>
            </div>
          </div>
        </section>

        {/* Right Card: Global SHAP Feature Importances (Top 10) */}
        <section className="xl:col-span-5 rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs flex flex-col">
          <div className="mb-4">
            <h3 className="text-sm font-semibold text-slate-900">
              Global SHAP Feature Importances (Top 10)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Mean |SHAP| via {shap.explainer} on{" "}
              <span className="font-numeric">
                {shap.sample_rows.toLocaleString()}
              </span>{" "}
              stratified OOF rows
            </p>
          </div>

          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={topShap}
                layout="vertical"
                margin={{ top: 4, right: 48, left: 6, bottom: 4 }}
              >
                <CartesianGrid
                  strokeDasharray="3 3"
                  stroke="#E2E8F0"
                  horizontal={false}
                />
                <XAxis
                  type="number"
                  tick={{ fontSize: 11, fill: "#64748B" }}
                  tickLine={false}
                  axisLine={{ stroke: "#E2E8F0" }}
                  tickFormatter={(v) => Number(v).toFixed(2)}
                />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={140}
                  tick={{ fontSize: 11, fill: "#0F172A" }}
                  tickLine={false}
                  axisLine={false}
                />
                <Tooltip content={<ShapTooltip />} cursor={{ fill: "#F1F5F9" }} />
                <Bar
                  dataKey="mean_abs_shap"
                  fill="#4F46E5"
                  radius={[0, 6, 6, 0]}
                  barSize={18}
                  isAnimationActive={false}
                >
                  <LabelList
                    dataKey="mean_abs_shap"
                    position="right"
                    formatter={(val) =>
                      typeof val === "number" ? val.toFixed(3) : ""
                    }
                    style={{
                      fontSize: "11px",
                      fill: "#334155",
                      fontFamily: "var(--font-mono)",
                    }}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>
    </div>
  );
}
