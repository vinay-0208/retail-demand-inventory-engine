import type { CSSProperties } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
import type {
  OptimizeReorderResponse,
  PairMetadata,
  StoreInfo,
} from "../types/inventory";
import { downloadReplenishmentCsv } from "../api/client";

interface ControlSidebarProps {
  stores: StoreInfo[];
  storePairs: PairMetadata[];
  selectedStoreId: number;
  selectedSkuId: number;
  serviceLevel: number;
  leadTimeDays: number;
  currentStock: number;
  optimization: OptimizeReorderResponse | undefined;
  isFetching: boolean;
  onStoreChange: (storeId: number) => void;
  onSkuChange: (skuId: number) => void;
  onServiceLevelChange: (value: number) => void;
  onLeadTimeChange: (value: number) => void;
  onCurrentStockChange: (value: number) => void;
}

function sliderStyle(value: number, min: number, max: number): CSSProperties {
  return {
    "--control-value": value,
    "--attr-min": min,
    "--attr-max": max,
  } as CSSProperties;
}

export function ControlSidebar({
  stores,
  storePairs,
  selectedStoreId,
  selectedSkuId,
  serviceLevel,
  leadTimeDays,
  currentStock,
  optimization,
  isFetching,
  onStoreChange,
  onSkuChange,
  onServiceLevelChange,
  onLeadTimeChange,
  onCurrentStockChange,
}: ControlSidebarProps) {
  const serviceLevelPct = (serviceLevel * 100).toFixed(1);
  const deltaUnits = optimization
    ? optimization.current_stock - optimization.reorder_point
    : 0;

  return (
    <aside className="w-full lg:w-[320px] lg:shrink-0 flex flex-col gap-4">
      {/* Section 1: Scenario Parameters */}
      <section className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <SlidersHorizontal className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900">
              Scenario Parameters
            </h2>
          </div>
          <span
            className={`text-[11px] font-medium ${
              isFetching ? "text-indigo-600" : "text-slate-400"
            }`}
          >
            {isFetching ? "Syncing..." : "Live"}
          </span>
        </div>

        <div className="space-y-3">
          <div>
            <label
              htmlFor="store-select"
              className="block text-xs font-medium text-slate-700 mb-1.5"
            >
              Store location
            </label>
            <select
              id="store-select"
              value={selectedStoreId}
              onChange={(e) => onStoreChange(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900 focus:border-indigo-600 focus:outline-none focus:ring-2 focus:ring-indigo-600/20"
            >
              {stores.map((s) => (
                <option key={s.store_id} value={s.store_id}>
                  Store {s.store_id} · {s.city} ({s.store_type})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="sku-select"
              className="block text-xs font-medium text-slate-700 mb-1.5"
            >
              Product SKU ({storePairs.length} active)
            </label>
            <select
              id="sku-select"
              value={selectedSkuId}
              onChange={(e) => onSkuChange(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-900 focus:border-indigo-600 focus:outline-none focus:ring-2 focus:ring-indigo-600/20"
            >
              {storePairs.map((p) => (
                <option key={p.sku_id} value={p.sku_id}>
                  SKU {p.sku_id} · {p.family}
                  {p.perishable ? " (Perishable)" : ""}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="border-t border-slate-100 pt-3.5 space-y-3.5">
          <div>
            <div className="flex items-center justify-between text-xs mb-0.5">
              <label
                htmlFor="service-level-slider"
                className="font-medium text-slate-700"
              >
                Target service level
              </label>
              <span className="font-numeric font-semibold text-indigo-600">
                {serviceLevelPct}%
              </span>
            </div>
            <input
              id="service-level-slider"
              type="range"
              className="control-slider"
              min={0.85}
              max={0.995}
              step={0.005}
              value={serviceLevel}
              aria-valuetext={`${serviceLevelPct} percent target service level`}
              style={sliderStyle(serviceLevel, 0.85, 0.995)}
              onChange={(e) => onServiceLevelChange(Number(e.target.value))}
            />
            <div className="flex justify-between text-[11px] font-numeric text-slate-400">
              <span>85.0%</span>
              <span>95.0%</span>
              <span>99.5%</span>
            </div>
          </div>

          <div>
            <div className="flex items-center justify-between text-xs mb-0.5">
              <label
                htmlFor="lead-time-slider"
                className="font-medium text-slate-700"
              >
                Supplier lead time
              </label>
              <span className="font-numeric font-semibold text-indigo-600">
                {leadTimeDays} {leadTimeDays === 1 ? "day" : "days"}
              </span>
            </div>
            <input
              id="lead-time-slider"
              type="range"
              className="control-slider"
              min={1}
              max={14}
              step={1}
              value={leadTimeDays}
              aria-valuetext={`${leadTimeDays} days supplier lead time`}
              style={sliderStyle(leadTimeDays, 1, 14)}
              onChange={(e) => onLeadTimeChange(Number(e.target.value))}
            />
            <div className="flex justify-between text-[11px] font-numeric text-slate-400">
              <span>1d</span>
              <span>7d</span>
              <span>14d</span>
            </div>
          </div>

          <div>
            <label
              htmlFor="current-stock-input"
              className="block text-xs font-medium text-slate-700 mb-1.5"
            >
              Current on-hand stock (units)
            </label>
            <input
              id="current-stock-input"
              type="number"
              min={0}
              step={1}
              value={Number.isFinite(currentStock) ? currentStock : 0}
              onChange={(e) => {
                const parsed = Number(e.target.value);
                onCurrentStockChange(
                  Number.isFinite(parsed) && parsed >= 0 ? parsed : 0
                );
              }}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-numeric font-medium text-slate-900 focus:border-indigo-600 focus:outline-none focus:ring-2 focus:ring-indigo-600/20"
            />
          </div>
        </div>
      </section>

      {/* Section 2: Replenishment Decision Card */}
      <section className="rounded-xl border border-slate-200/80 bg-white p-5 shadow-xs space-y-3.5">
        <h2 className="text-sm font-semibold text-slate-900">
          Replenishment Decision
        </h2>

        {optimization ? (
          <>
            <div
              className={`rounded-lg border p-3.5 ${
                optimization.order_triggered
                  ? "border-amber-300 bg-amber-50/90"
                  : "border-emerald-200 bg-emerald-50/80"
              }`}
            >
              <div className="flex items-start gap-2.5">
                {optimization.order_triggered ? (
                  <AlertTriangle className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
                ) : (
                  <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0 mt-0.5" />
                )}
                <div className="min-w-0">
                  <div
                    className={`text-xs font-semibold ${
                      optimization.order_triggered
                        ? "text-amber-900"
                        : "text-emerald-900"
                    }`}
                  >
                    {optimization.order_triggered
                      ? `Reorder Triggered — Order ${optimization.advisory_order_qty.toFixed(1)} EOQ`
                      : "Stock Above Reorder Point"}
                  </div>
                  <p
                    className={`mt-1 text-xs font-numeric ${
                      optimization.order_triggered
                        ? "text-amber-800"
                        : "text-emerald-800"
                    }`}
                  >
                    {optimization.order_triggered
                      ? `Deficit of ${Math.abs(deltaUnits).toFixed(1)} units below ROP (${optimization.reorder_point.toFixed(1)})`
                      : `Buffer of +${deltaUnits.toFixed(1)} units above ROP (${optimization.reorder_point.toFixed(1)})`}
                  </p>
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={() => downloadReplenishmentCsv(optimization)}
              className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-3.5 py-2.5 text-xs font-semibold text-white hover:bg-indigo-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-indigo-600 cursor-pointer transition-colors"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export Replenishment CSV</span>
            </button>

            <div className="flex items-center justify-between text-[11px] text-slate-500 pt-0.5">
              <span className="inline-flex items-center gap-1.5">
                <ShieldCheck className="h-3.5 w-3.5 text-emerald-600" />
                Human approval required
              </span>
              <span className="font-numeric text-slate-400">
                CSV formula-safe
              </span>
            </div>
          </>
        ) : (
          <div className="rounded-lg border border-dashed border-slate-200 bg-slate-50/70 p-4 text-xs text-slate-500">
            Computing advisory replenishment policy...
          </div>
        )}
      </section>
    </aside>
  );
}
