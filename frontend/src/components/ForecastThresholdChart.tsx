import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { OptimizeReorderResponse } from "../types/inventory";

interface ForecastThresholdChartProps {
  data: OptimizeReorderResponse;
}

interface CombinedChartRow {
  date: string;
  label: string;
  actualDemand: number | null;
  forecastDemand: number | null;
}

function shortDate(iso: string): string {
  return iso.slice(5); // MM-DD
}

export function ForecastThresholdChart({ data }: ForecastThresholdChartProps) {
  const historyRows: CombinedChartRow[] = data.historical_30d.map((pt) => ({
    date: pt.date,
    label: shortDate(pt.date),
    actualDemand: Number(pt.adjusted_demand.toFixed(2)),
    forecastDemand: null,
  }));

  const forecastRows: CombinedChartRow[] = data.forecast.map((pt) => ({
    date: pt.date,
    label: shortDate(pt.date),
    actualDemand: null,
    forecastDemand: Number(pt.predicted_demand.toFixed(2)),
  }));

  // Connect the final historical point seamlessly into the forecast line
  if (historyRows.length > 0 && forecastRows.length > 0) {
    historyRows[historyRows.length - 1] = {
      ...historyRows[historyRows.length - 1],
      forecastDemand: historyRows[historyRows.length - 1].actualDemand,
    };
  }

  const chartData = [...historyRows, ...forecastRows];
  const maxSeriesVal = Math.max(
    data.reorder_point,
    data.safety_stock,
    ...chartData.map((r) => Math.max(r.actualDemand ?? 0, r.forecastDemand ?? 0))
  );
  const yUpper = Math.ceil(maxSeriesVal * 1.15) || 10;

  return (
    <section className="rounded-lg border border-[#DCE1E8] bg-white p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
        <div>
          <h3 className="text-sm font-semibold text-[#141820]">
            30-Day Demand History &amp; LightGBM Forecast Thresholds
          </h3>
          <p className="text-xs text-[#4B5565] mt-0.5">
            Stockout-imputed trailing demand vs. clamped H=7 forecast with ROP and Safety Stock overlays
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs font-numeric text-[#475569]">
          <span>
            Mean Forecast:{" "}
            <strong className="text-[#0E7490]">{data.forecast_daily_mean.toFixed(2)}/d</strong>
          </span>
          <span>
            LT Demand ({data.lead_time_days}d):{" "}
            <strong className="text-[#141820]">{data.lead_time_demand.toFixed(1)}</strong>
          </span>
        </div>
      </div>

      <div className="h-[310px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={chartData} margin={{ top: 12, right: 20, left: 4, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
            <XAxis
              dataKey="label"
              tick={{ fontSize: 11, fill: "#475569" }}
              interval="preserveStartEnd"
              minTickGap={22}
            />
            <YAxis
              domain={[0, yUpper]}
              tick={{ fontSize: 11, fill: "#475569" }}
              width={48}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#FFFFFF",
                borderColor: "#CBD5E1",
                borderRadius: "8px",
                fontSize: "12px",
              }}
              labelFormatter={(label) => `Date: ${String(label)}`}
              formatter={(value, name) => [
                typeof value === "number" ? `${value.toFixed(2)} units` : "—",
                String(name),
              ]}
            />
            <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "8px" }} />
            <Area
              type="monotone"
              dataKey="actualDemand"
              name="Trailing Demand (Imputed)"
              stroke="#475569"
              strokeWidth={1.75}
              fill="#CBD5E1"
              fillOpacity={0.35}
              connectNulls={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="forecastDemand"
              name="LightGBM Forecast"
              stroke="#0E7490"
              strokeWidth={2.5}
              dot={{ r: 3, fill: "#0E7490" }}
              activeDot={{ r: 5 }}
              connectNulls={false}
              isAnimationActive={false}
            />
            <ReferenceLine
              y={data.reorder_point}
              stroke="#C2410C"
              strokeDasharray="6 4"
              strokeWidth={2}
              label={{
                value: `ROP (${data.reorder_point.toFixed(1)})`,
                position: "insideTopRight",
                fill: "#C2410C",
                fontSize: 11,
                fontWeight: 600,
              }}
            />
            <ReferenceLine
              y={data.safety_stock}
              stroke="#15803D"
              strokeDasharray="4 4"
              strokeWidth={1.75}
              label={{
                value: `Safety Stock (${data.safety_stock.toFixed(1)})`,
                position: "insideBottomRight",
                fill: "#15803D",
                fontSize: 11,
                fontWeight: 600,
              }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
