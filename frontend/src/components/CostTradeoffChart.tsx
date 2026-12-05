import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { OptimizeReorderResponse } from "../types/inventory";

interface CostTradeoffChartProps {
  data: OptimizeReorderResponse;
  activeServiceLevel: number;
}

interface TooltipPayloadItem {
  name?: string;
  value?: number;
  color?: string;
}

interface CostTooltipProps {
  active?: boolean;
  label?: number | string;
  payload?: TooltipPayloadItem[];
}

function formatUsdCompact(val: number): string {
  return `$${val.toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
}

function formatUsdExact(val: number): string {
  return `$${val.toLocaleString("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function CostTooltip({ active, label, payload }: CostTooltipProps) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }

  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3.5 py-2.5 shadow-md text-xs space-y-1.5">
      <div className="font-semibold text-slate-900 font-numeric border-b border-slate-100 pb-1">
        Service Level: {label}%
      </div>
      {payload.map((entry) => (
        <div
          key={entry.name}
          className="flex items-center justify-between gap-4"
        >
          <span className="inline-flex items-center gap-1.5 text-slate-600">
            <span
              className="h-2 w-2 rounded-full shrink-0"
              style={{ backgroundColor: entry.color }}
            />
            {entry.name}
          </span>
          <span className="font-numeric font-semibold text-slate-900">
            {typeof entry.value === "number" ? formatUsdExact(entry.value) : "—"}
          </span>
        </div>
      ))}
    </div>
  );
}

export function CostTradeoffChart({
  data,
  activeServiceLevel,
}: CostTradeoffChartProps) {
  const curveData = data.cost_tradeoff_curve.map((pt) => ({
    ...pt,
    serviceLevelPct: Number((pt.service_level * 100).toFixed(1)),
  }));

  const activePct = Number((activeServiceLevel * 100).toFixed(1));

  return (
    <section className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs flex flex-col">
      <div className="flex flex-wrap items-start justify-between gap-2 mb-4">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            Holding vs. Stockout Penalty Cost Frontier
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Annualized cost curve across service levels 85.0%–99.5% (2× margin goodwill penalty)
          </p>
        </div>
        <span className="rounded-md bg-amber-50 border border-amber-200 px-2 py-0.5 text-[11px] font-numeric font-medium text-amber-800">
          Active α = {activePct.toFixed(1)}%
        </span>
      </div>

      <div className="h-[246px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={curveData}
            margin={{ top: 18, right: 16, left: 8, bottom: 4 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
            <XAxis
              dataKey="serviceLevelPct"
              type="number"
              domain={[85, 99.5]}
              tickFormatter={(v) => `${v}%`}
              tick={{ fontSize: 11, fill: "#64748B" }}
              tickLine={false}
              axisLine={{ stroke: "#E2E8F0" }}
            />
            <YAxis
              tickFormatter={(v) => formatUsdCompact(Number(v))}
              tick={{ fontSize: 11, fill: "#64748B" }}
              tickLine={false}
              axisLine={false}
              width={60}
            />
            <Tooltip content={<CostTooltip />} />
            <Legend
              wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }}
              iconType="circle"
            />
            <Line
              type="monotone"
              dataKey="annual_holding_cost"
              name="Holding Cost"
              stroke="#4F46E5"
              strokeWidth={2.25}
              dot={{ r: 3 }}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="expected_stockout_penalty_cost"
              name="Stockout Penalty"
              stroke="#E11D48"
              strokeWidth={2.25}
              dot={{ r: 3 }}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="total_annual_cost"
              name="Total Annual Cost"
              stroke="#0F172A"
              strokeWidth={2}
              strokeDasharray="5 3"
              dot={{ r: 2.5 }}
              isAnimationActive={false}
            />
            <ReferenceLine
              x={activePct}
              stroke="#D97706"
              strokeWidth={2}
              strokeDasharray="4 3"
              label={{
                value: `α ${activePct}%`,
                position: "top",
                fill: "#B45309",
                fontSize: 11,
                fontWeight: 600,
              }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>

      {/* Annualized Policy Cost Breakdown Well */}
      <dl
        aria-label="Annualized Policy Cost Breakdown"
        className="mt-4 grid grid-cols-2 sm:grid-cols-4 gap-2.5 rounded-lg border border-slate-200/60 bg-slate-50/80 p-3"
      >
        <div>
          <dt className="text-[11px] text-slate-500">Annual Holding</dt>
          <dd className="mt-0.5 text-xs font-semibold font-numeric text-indigo-700">
            {formatUsdExact(data.annual_holding_cost)}
          </dd>
        </div>
        <div>
          <dt className="text-[11px] text-slate-500">Annual Ordering</dt>
          <dd className="mt-0.5 text-xs font-semibold font-numeric text-slate-800">
            {formatUsdExact(data.annual_ordering_cost)}
          </dd>
        </div>
        <div>
          <dt className="text-[11px] text-slate-500">Stockout Penalty</dt>
          <dd className="mt-0.5 text-xs font-semibold font-numeric text-rose-700">
            {formatUsdExact(data.expected_stockout_penalty_cost)}
          </dd>
        </div>
        <div>
          <dt className="text-[11px] text-slate-500">Total Annual Cost</dt>
          <dd className="mt-0.5 text-xs font-bold font-numeric text-slate-900">
            {formatUsdExact(data.total_annual_cost)}
          </dd>
        </div>
      </dl>
    </section>
  );
}
