import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { BacktestSummaryResponse } from "../types/inventory";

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
    <div className="space-y-5">
      {/* 60-Day Financial Impact KPI Strip */}
      <section aria-label="60-Day Historical Backtest Financial Impact">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
          <h3 className="text-sm font-semibold text-[#141820]">
            Verified 60-Day Financial Replay ({bt.window_start} to {bt.window_end})
          </h3>
          <span className="text-xs font-numeric text-[#4B5565]">
            {bt.simulated_pairs.toLocaleString()} SKU-store pairs · α = {(bt.service_level * 100).toFixed(0)}% vs. Static {bt.static_cover_days}-day cover
          </span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
          <div className="rounded-lg border border-[#DCE1E8] bg-white p-4">
            <div className="text-xs text-[#4B5565]">Achieved Fill Rate (ML + OR)</div>
            <div className="mt-1.5 text-2xl font-bold font-numeric text-[#15803D]">
              {bt.ml_or_policy.achieved_fill_rate_pct.toFixed(2)}%
            </div>
            <div className="mt-1 text-xs text-[#64748B] font-numeric">
              Static baseline: {bt.static_baseline.achieved_fill_rate_pct.toFixed(2)}% (+
              {(
                bt.ml_or_policy.achieved_fill_rate_pct -
                bt.static_baseline.achieved_fill_rate_pct
              ).toFixed(2)}{" "}
              pp)
            </div>
          </div>

          <div className="rounded-lg border border-[#DCE1E8] bg-white p-4">
            <div className="text-xs text-[#4B5565]">Stockout Days Reduced</div>
            <div className="mt-1.5 text-2xl font-bold font-numeric text-[#0E7490]">
              -{bt.financial_impact.stockout_day_reduction_pct.toFixed(2)}%
            </div>
            <div className="mt-1 text-xs text-[#64748B] font-numeric">
              {bt.financial_impact.stockout_days_prevented.toLocaleString()} days prevented (
              {bt.ml_or_policy.stockout_days.toLocaleString()} vs.{" "}
              {bt.static_baseline.stockout_days.toLocaleString()})
            </div>
          </div>

          <div className="rounded-lg border border-[#DCE1E8] bg-white p-4">
            <div className="text-xs text-[#4B5565]">Net Working Capital Saved</div>
            <div className="mt-1.5 text-2xl font-bold font-numeric text-[#141820]">
              ${bt.financial_impact.net_working_capital_saved_usd.toLocaleString("en-US", {
                minimumFractionDigits: 2,
                maximumFractionDigits: 2,
              })}
            </div>
            <div className="mt-1 text-xs text-[#64748B] font-numeric">
              {formatCurrencyCompact(bt.financial_impact.working_capital_freed_usd)} freed +{" "}
              {formatCurrencyCompact(bt.financial_impact.avoided_lost_margin_usd)} margin saved
            </div>
          </div>

          <div className="rounded-lg border border-[#DCE1E8] bg-white p-4">
            <div className="text-xs text-[#4B5565]">Total 60-Day Operating Cost Reduction</div>
            <div className="mt-1.5 text-2xl font-bold font-numeric text-[#C2410C]">
              -{formatCurrencyCompact(bt.financial_impact.total_cost_saved_usd)}
            </div>
            <div className="mt-1 text-xs text-[#64748B] font-numeric">
              -{bt.financial_impact.total_cost_reduction_pct.toFixed(2)}% total cost (includes{" "}
              {formatCurrencyCompact(bt.financial_impact.avoided_spoilage_usd)} avoided spoilage)
            </div>
          </div>
        </div>
      </section>

      {/* Benchmark Table + Horizontal SHAP BarChart */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* 3-Fold Model WAPE Comparison Table */}
        <section className="xl:col-span-7 rounded-lg border border-[#DCE1E8] bg-white p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
            <div>
              <h3 id="benchmark-table-caption" className="text-sm font-semibold text-[#141820]">
                3-Fold Rolling-Origin Model Benchmark
              </h3>
              <p className="text-xs text-[#4B5565] mt-0.5">
                LightGBM reduces WAPE by{" "}
                <strong className="text-[#0E7490] font-numeric">
                  {bench.wape_reduction_vs_seasonal_naive_pct.toFixed(2)}%
                </strong>{" "}
                vs. Seasonal Naive and{" "}
                <strong className="text-[#0E7490] font-numeric">
                  {bench.wape_reduction_vs_moving_avg_14_pct.toFixed(2)}%
                </strong>{" "}
                vs. 14-Day MA
              </p>
            </div>
          </div>

          <div
            tabIndex={0}
            role="region"
            aria-labelledby="benchmark-table-caption"
            className="table-wrapper rounded-md border border-[#E2E8F0]"
          >
            <table className="data-table text-xs">
              <caption className="sr-only">
                3-Fold Rolling-Origin Out-of-Sample Model WAPE and MAE Benchmark
              </caption>
              <thead>
                <tr className="text-left text-[#334155]">
                  <th scope="col" className="px-3.5 py-2.5 font-semibold border-b border-[#E2E8F0]">
                    Model
                  </th>
                  <th scope="col" className="px-3 py-2.5 font-semibold text-right border-b border-[#E2E8F0]">
                    Mean WAPE
                  </th>
                  <th scope="col" className="px-3 py-2.5 font-semibold text-right border-b border-[#E2E8F0]">
                    Mean MAE
                  </th>
                  <th scope="col" className="px-3 py-2.5 font-semibold text-right border-b border-[#E2E8F0]">
                    Fast WAPE
                  </th>
                  <th scope="col" className="px-3 py-2.5 font-semibold text-right border-b border-[#E2E8F0]">
                    Medium WAPE
                  </th>
                  <th scope="col" className="px-3 py-2.5 font-semibold text-right border-b border-[#E2E8F0]">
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
                          ? "bg-[#F0FDFA] font-semibold text-[#0F172A]"
                          : "text-[#334155]"
                      }
                    >
                      <th
                        scope="row"
                        className={`px-3.5 py-2.5 text-left border-b border-[#F1F5F9] whitespace-nowrap ${
                          isChampion ? "!bg-[#F0FDFA] text-[#0E7490]" : ""
                        }`}
                      >
                        {MODEL_LABELS[key] ?? key}
                      </th>
                      <td className="px-3 py-2.5 text-right font-numeric border-b border-[#F1F5F9]">
                        {row.mean_wape.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-numeric border-b border-[#F1F5F9]">
                        {row.mean_mae.toFixed(4)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-numeric border-b border-[#F1F5F9]">
                        {row.by_velocity_tier?.Fast?.mean_wape.toFixed(4) ?? "—"}
                      </td>
                      <td className="px-3 py-2.5 text-right font-numeric border-b border-[#F1F5F9]">
                        {row.by_velocity_tier?.Medium?.mean_wape.toFixed(4) ?? "—"}
                      </td>
                      <td className="px-3 py-2.5 text-right font-numeric border-b border-[#F1F5F9]">
                        {row.by_velocity_tier?.Slow?.mean_wape.toFixed(4) ?? "—"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {/* Horizontal SHAP Feature Importance BarChart */}
        <section className="xl:col-span-5 rounded-lg border border-[#DCE1E8] bg-white p-5">
          <div className="mb-3">
            <h3 className="text-sm font-semibold text-[#141820]">
              Global SHAP Feature Importances (Top 10)
            </h3>
            <p className="text-xs text-[#4B5565] mt-0.5">
              Mean |SHAP| via {shap.explainer} across {shap.sample_rows.toLocaleString()} stratified OOF rows
            </p>
          </div>

          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={topShap}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 12, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fontSize: 11, fill: "#475569" }}
                  tickFormatter={(v) => Number(v).toFixed(2)}
                />
                <YAxis
                  type="category"
                  dataKey="feature"
                  width={122}
                  tick={{ fontSize: 11, fill: "#141820" }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#FFFFFF",
                    borderColor: "#CBD5E1",
                    borderRadius: "8px",
                    fontSize: "12px",
                  }}
                  formatter={(value) => [
                    typeof value === "number" ? value.toFixed(4) : "—",
                    "Mean |SHAP|",
                  ]}
                />
                <Bar
                  dataKey="mean_abs_shap"
                  fill="#0E7490"
                  radius={[0, 4, 4, 0]}
                  barSize={16}
                  isAnimationActive={false}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>
    </div>
  );
}
