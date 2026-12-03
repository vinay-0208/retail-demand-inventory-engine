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

interface TooltipPayloadItem {
  name?: string;
  value?: number | null;
  color?: string;
}

interface CustomTooltipProps {
  active?: boolean;
  label?: string;
  payload?: TooltipPayloadItem[];
  rop: number;
  safetyStock: number;
}

function ForecastTooltip({
  active,
  label,
  payload,
  rop,
  safetyStock,
}: CustomTooltipProps) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }

  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3.5 py-2.5 shadow-md text-xs space-y-1.5">
      <div className="font-semibold text-slate-900 font-numeric border-b border-slate-100 pb-1">
        Date: {label}
      </div>
      {payload.map((entry) => {
        if (entry.value === null || entry.value === undefined) return null;
        return (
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
              {Number(entry.value).toFixed(2)} units
            </span>
          </div>
        );
      })}
      <div className="border-t border-slate-100 pt-1 space-y-0.5 text-[11px]">
        <div className="flex items-center justify-between gap-4 text-amber-700">
          <span>Reorder Point (ROP)</span>
          <span className="font-numeric font-semibold">{rop.toFixed(1)}</span>
        </div>
        <div className="flex items-center justify-between gap-4 text-emerald-700">
          <span>Safety Stock Floor</span>
          <span className="font-numeric font-semibold">
            {safetyStock.toFixed(1)}
          </span>
        </div>
      </div>
    </div>
  );
}

function shortDate(iso: string): string {
  return iso.slice(5);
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
  const yUpper = Math.ceil(maxSeriesVal * 1.18) || 10;

  return (
    <section className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs flex flex-col">
      <div className="flex flex-wrap items-start justify-between gap-2 mb-4">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            30-Day Demand History &amp; LightGBM Forecast
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Imputed trailing demand vs. 7-day clamped forecast with policy thresholds
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-[11px] font-numeric">
          <span className="inline-flex items-center gap-1.5 rounded-md bg-amber-50 border border-amber-200 px-2 py-0.5 font-medium text-amber-800">
            ROP {data.reorder_point.toFixed(1)}
          </span>
          <span className="inline-flex items-center gap-1.5 rounded-md bg-emerald-50 border border-emerald-200 px-2 py-0.5 font-medium text-emerald-800">
            SS {data.safety_stock.toFixed(1)}
          </span>
        </div>
      </div>

      <div className="h-[320px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart
            data={chartData}
            margin={{ top: 18, right: 16, left: 4, bottom: 4 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
            <XAxis
              dataKey="label"
              tick={{ fontSize: 11, fill: "#64748B" }}
              tickLine={false}
              axisLine={{ stroke: "#E2E8F0" }}
              interval="preserveStartEnd"
              minTickGap={26}
            />
            <YAxis
              domain={[0, yUpper]}
              tick={{ fontSize: 11, fill: "#64748B" }}
              tickLine={false}
              axisLine={false}
              width={44}
            />
            <Tooltip
              content={
                <ForecastTooltip
                  rop={data.reorder_point}
                  safetyStock={data.safety_stock}
                />
              }
            />
            <Legend
              wrapperStyle={{ fontSize: "12px", paddingTop: "10px" }}
              iconType="circle"
            />
            <Area
              type="monotone"
              dataKey="actualDemand"
              name="Trailing 30d Demand"
              stroke="#64748B"
              strokeWidth={1.75}
              fill="#E2E8F0"
              fillOpacity={0.5}
              connectNulls={false}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="forecastDemand"
              name="7d LightGBM Forecast"
              stroke="#4F46E5"
              strokeWidth={2.5}
              dot={{ r: 3.5, fill: "#4F46E5", stroke: "#FFFFFF", strokeWidth: 1.5 }}
              activeDot={{ r: 5.5, fill: "#4F46E5" }}
              connectNulls={false}
              isAnimationActive={false}
            />
            <ReferenceLine
              y={data.reorder_point}
              stroke="#D97706"
              strokeDasharray="6 4"
              strokeWidth={2}
              label={{
                value: `ROP · ${data.reorder_point.toFixed(1)}`,
                position: "insideTopLeft",
                fill: "#B45309",
                fontSize: 11,
                fontWeight: 600,
                dy: -4,
              }}
            />
            <ReferenceLine
              y={data.safety_stock}
              stroke="#059669"
              strokeDasharray="4 4"
              strokeWidth={1.75}
              label={{
                value: `Safety Stock · ${data.safety_stock.toFixed(1)}`,
                position: "insideBottomLeft",
                fill: "#047857",
                fontSize: 11,
                fontWeight: 600,
                dy: 4,
              }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
