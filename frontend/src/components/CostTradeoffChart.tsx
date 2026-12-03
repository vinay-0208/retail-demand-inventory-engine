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

function formatUsd(val: number): string {
  return `$${val.toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
}

export function CostTradeoffChart({ data, activeServiceLevel }: CostTradeoffChartProps) {
  const curveData = data.cost_tradeoff_curve.map((pt) => ({
    ...pt,
    serviceLevelPct: Number((pt.service_level * 100).toFixed(1)),
  }));

  const activePct = Number((activeServiceLevel * 100).toFixed(1));

  return (
    <section className="rounded-lg border border-[#DCE1E8] bg-white p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
        <div>
          <h3 className="text-sm font-semibold text-[#141820]">
            Annual Holding vs. Stockout Penalty Cost Trade-Off
          </h3>
          <p className="text-xs text-[#4B5565] mt-0.5">
            Convex cost frontier across service levels 85.0%–99.5% with active slider marker
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs font-numeric text-[#475569]">
          <span>
            Holding:{" "}
            <strong className="text-[#0E7490]">{formatUsd(data.annual_holding_cost)}</strong>
          </span>
          <span>
            Stockout:{" "}
            <strong className="text-[#B91C1C]">
              {formatUsd(data.expected_stockout_penalty_cost)}
            </strong>
          </span>
        </div>
      </div>

      <div className="h-[310px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={curveData} margin={{ top: 12, right: 20, left: 10, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
            <XAxis
              dataKey="serviceLevelPct"
              type="number"
              domain={[85, 99.5]}
              tickFormatter={(v) => `${v}%`}
              tick={{ fontSize: 11, fill: "#475569" }}
            />
            <YAxis
              tickFormatter={(v) => formatUsd(Number(v))}
              tick={{ fontSize: 11, fill: "#475569" }}
              width={64}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#FFFFFF",
                borderColor: "#CBD5E1",
                borderRadius: "8px",
                fontSize: "12px",
              }}
              labelFormatter={(label) => `Service Level: ${String(label)}%`}
              formatter={(value, name) => [
                typeof value === "number" ? `$${value.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : "—",
                String(name),
              ]}
            />
            <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
            <Line
              type="monotone"
              dataKey="annual_holding_cost"
              name="Annual Holding Cost"
              stroke="#0E7490"
              strokeWidth={2.25}
              dot={{ r: 3 }}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="expected_stockout_penalty_cost"
              name="Stockout Penalty Cost"
              stroke="#B91C1C"
              strokeWidth={2.25}
              dot={{ r: 3 }}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="total_annual_cost"
              name="Total Annual Cost"
              stroke="#141820"
              strokeWidth={2}
              strokeDasharray="5 3"
              dot={{ r: 2.5 }}
              isAnimationActive={false}
            />
            <ReferenceLine
              x={activePct}
              stroke="#C2410C"
              strokeWidth={2}
              strokeDasharray="4 3"
              label={{
                value: `Active ${activePct}%`,
                position: "top",
                fill: "#C2410C",
                fontSize: 11,
                fontWeight: 600,
              }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
