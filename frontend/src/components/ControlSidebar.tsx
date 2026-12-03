import type { CSSProperties } from "react";
import { AlertTriangle, CheckCircle2, Download, PackageCheck, ShieldAlert } from "lucide-react";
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

  return (
    <aside className="w-full lg:w-[336px] lg:shrink-0 border-b lg:border-b-0 lg:border-r border-[#DCE1E8] bg-white p-5 flex flex-col gap-5">
      <div>
        <h2 className="text-base font-semibold text-[#141820]">
          Replenishment Controls
        </h2>
        <p className="mt-1 text-xs text-[#4B5565] leading-relaxed">
          Adjust service targets and lead times to simulate advisory reorder thresholds in real time.
        </p>
      </div>

      {/* Store & SKU Selectors */}
      <div className="space-y-3.5">
        <div>
          <label
            htmlFor="store-select"
            className="block text-xs font-medium text-[#334155] mb-1.5"
          >
            Store location
          </label>
          <select
            id="store-select"
            value={selectedStoreId}
            onChange={(e) => onStoreChange(Number(e.target.value))}
            className="w-full rounded-md border border-[#CBD5E1] bg-white px-3 py-2 text-sm text-[#141820] focus:border-[#0E7490] focus:outline-none focus:ring-2 focus:ring-[#0E7490]/20"
          >
            {stores.map((s) => (
              <option key={s.store_id} value={s.store_id}>
                Store {s.store_id} — {s.city} ({s.store_type})
              </option>
            ))}
          </select>
        </div>

        <div>
          <label
            htmlFor="sku-select"
            className="block text-xs font-medium text-[#334155] mb-1.5"
          >
            Product SKU ({storePairs.length} active)
          </label>
          <select
            id="sku-select"
            value={selectedSkuId}
            onChange={(e) => onSkuChange(Number(e.target.value))}
            className="w-full rounded-md border border-[#CBD5E1] bg-white px-3 py-2 text-sm text-[#141820] focus:border-[#0E7490] focus:outline-none focus:ring-2 focus:ring-[#0E7490]/20"
          >
            {storePairs.map((p) => (
              <option key={p.sku_id} value={p.sku_id}>
                SKU {p.sku_id} — {p.family}
                {p.perishable ? " (Perishable)" : ""}
              </option>
            ))}
          </select>
        </div>
      </div>

      <hr className="border-[#E5E9F0]" />

      {/* Native Range Sliders */}
      <div className="space-y-4">
        <div>
          <div className="flex items-center justify-between text-xs mb-1">
            <label htmlFor="service-level-slider" className="font-medium text-[#334155]">
              Target service level
            </label>
            <span className="font-numeric font-semibold text-[#0E7490]">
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
            aria-valuetext={`${serviceLevelPct} percent service level`}
            style={sliderStyle(serviceLevel, 0.85, 0.995)}
            onChange={(e) => onServiceLevelChange(Number(e.target.value))}
          />
          <div className="flex justify-between text-[11px] font-numeric text-[#64748B]">
            <span>85.0%</span>
            <span>95.0%</span>
            <span>99.5%</span>
          </div>
        </div>

        <div>
          <div className="flex items-center justify-between text-xs mb-1">
            <label htmlFor="lead-time-slider" className="font-medium text-[#334155]">
              Supplier lead time
            </label>
            <span className="font-numeric font-semibold text-[#0E7490]">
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
          <div className="flex justify-between text-[11px] font-numeric text-[#64748B]">
            <span>1d</span>
            <span>7d</span>
            <span>14d</span>
          </div>
        </div>

        <div>
          <label
            htmlFor="current-stock-input"
            className="block text-xs font-medium text-[#334155] mb-1.5"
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
              onCurrentStockChange(Number.isFinite(parsed) && parsed >= 0 ? parsed : 0);
            }}
            className="w-full rounded-md border border-[#CBD5E1] bg-white px-3 py-2 text-sm font-numeric text-[#141820] focus:border-[#0E7490] focus:outline-none focus:ring-2 focus:ring-[#0E7490]/20"
          />
        </div>
      </div>

      <hr className="border-[#E5E9F0]" />

      {/* Advisory Status Badge & Live Readouts */}
      {optimization ? (
        <div className="space-y-3.5">
          <div
            className={`rounded-lg border p-3.5 ${
              optimization.order_triggered
                ? "border-[#FCA5A5] bg-[#FEF2F2]"
                : "border-[#BBF7D0] bg-[#F0FDF4]"
            }`}
          >
            <div className="flex items-start gap-2.5">
              {optimization.order_triggered ? (
                <AlertTriangle className="h-4 w-4 text-[#B91C1C] shrink-0 mt-0.5" />
              ) : (
                <CheckCircle2 className="h-4 w-4 text-[#15803D] shrink-0 mt-0.5" />
              )}
              <div className="min-w-0">
                <div
                  className={`text-xs font-semibold ${
                    optimization.order_triggered ? "text-[#991B1B]" : "text-[#166534]"
                  }`}
                >
                  {optimization.order_triggered
                    ? "Order Triggered (Advisory)"
                    : "Stock Above Reorder Point"}
                </div>
                <p className="mt-0.5 text-xs text-[#475569]">
                  {optimization.order_triggered
                    ? `Review and approve PO for ${optimization.advisory_order_qty.toFixed(1)} units.`
                    : `Buffer of ${(optimization.current_stock - optimization.reorder_point).toFixed(1)} units above ROP.`}
                </p>
              </div>
            </div>
          </div>

          <dl className="grid grid-cols-2 gap-2.5">
            <div className="rounded-md border border-[#E2E8F0] bg-[#F8FAFC] p-2.5">
              <dt className="text-[11px] text-[#475569]">Reorder Point</dt>
              <dd className="mt-0.5 text-base font-semibold font-numeric text-[#C2410C]">
                {optimization.reorder_point.toFixed(1)}
              </dd>
            </div>
            <div className="rounded-md border border-[#E2E8F0] bg-[#F8FAFC] p-2.5">
              <dt className="text-[11px] text-[#475569]">Safety Stock</dt>
              <dd className="mt-0.5 text-base font-semibold font-numeric text-[#15803D]">
                {optimization.safety_stock.toFixed(1)}
              </dd>
            </div>
            <div className="rounded-md border border-[#E2E8F0] bg-[#F8FAFC] p-2.5">
              <dt className="text-[11px] text-[#475569]">EOQ Batch</dt>
              <dd className="mt-0.5 text-base font-semibold font-numeric text-[#0E7490]">
                {optimization.eoq.toFixed(1)}
              </dd>
            </div>
            <div className="rounded-md border border-[#E2E8F0] bg-[#F8FAFC] p-2.5">
              <dt className="text-[11px] text-[#475569]">Residual σ</dt>
              <dd className="mt-0.5 text-base font-semibold font-numeric text-[#141820]">
                {optimization.residual_std.toFixed(2)}
              </dd>
            </div>
          </dl>

          {optimization.perishability_capped && (
            <div className="flex items-center gap-2 rounded-md border border-[#FDE68A] bg-[#FFFBEB] px-3 py-2 text-xs text-[#92400E]">
              <ShieldAlert className="h-4 w-4 shrink-0 text-[#B45309]" />
              <span>EOQ capped at 5-day perishable shelf life.</span>
            </div>
          )}

          <button
            type="button"
            onClick={() => downloadReplenishmentCsv(optimization)}
            className="w-full inline-flex items-center justify-center gap-2 rounded-md bg-[#141820] px-3.5 py-2.5 text-xs font-medium text-white hover:bg-[#1E293B] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#0E7490] cursor-pointer transition-colors"
          >
            <Download className="h-3.5 w-3.5" />
            <span>Export Replenishment CSV</span>
          </button>

          <div className="flex items-center justify-between text-[11px] text-[#64748B]">
            <span className="inline-flex items-center gap-1">
              <PackageCheck className="h-3.5 w-3.5 text-[#0E7490]" />
              Human approval required
            </span>
            <span>{isFetching ? "Updating..." : "Synced"}</span>
          </div>
        </div>
      ) : (
        <div className="rounded-md border border-dashed border-[#CBD5E1] p-4 text-xs text-[#64748B]">
          Loading replenishment policy...
        </div>
      )}
    </aside>
  );
}
