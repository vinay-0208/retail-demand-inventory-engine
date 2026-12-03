import { useEffect, useMemo, useRef, useState } from "react";
import type { KeyboardEvent } from "react";
import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import {
  Activity,
  AlertCircle,
  BarChart3,
  Boxes,
  Clock,
  Layers,
  Package,
  Shield,
  Sliders,
  TrendingUp,
} from "lucide-react";
import {
  fetchBacktestSummary,
  fetchMetadata,
  postOptimizeReorder,
  useDebouncedValue,
} from "./api/client";
import { ControlSidebar } from "./components/ControlSidebar";
import { ForecastThresholdChart } from "./components/ForecastThresholdChart";
import { CostTradeoffChart } from "./components/CostTradeoffChart";
import { BacktestAndShapPanel } from "./components/BacktestAndShapPanel";

type ActiveView = "simulator" | "audit";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 60_000,
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});

function DashboardWorkspace() {
  const [activeView, setActiveView] = useState<ActiveView>("simulator");
  const simulatorTabRef = useRef<HTMLButtonElement>(null);
  const auditTabRef = useRef<HTMLButtonElement>(null);

  const metadataQuery = useQuery({
    queryKey: ["metadata"],
    queryFn: fetchMetadata,
    staleTime: 5 * 60_000,
  });

  const backtestQuery = useQuery({
    queryKey: ["backtest-summary"],
    queryFn: fetchBacktestSummary,
    staleTime: 5 * 60_000,
  });

  const [selectedStoreId, setSelectedStoreId] = useState<number>(0);
  const [selectedSkuId, setSelectedSkuId] = useState<number>(0);
  const [serviceLevel, setServiceLevel] = useState<number>(0.95);
  const [leadTimeDays, setLeadTimeDays] = useState<number>(6);
  const [currentStock, setCurrentStock] = useState<number>(50);

  useEffect(() => {
    const meta = metadataQuery.data;
    if (!meta || meta.pairs.length === 0 || selectedStoreId !== 0) {
      return;
    }
    const initialPair = meta.pairs.find((p) => p.perishable) ?? meta.pairs[0];
    setSelectedStoreId(initialPair.store_id);
    setSelectedSkuId(initialPair.sku_id);
    setLeadTimeDays(initialPair.supplier_lead_time_days);
    setCurrentStock(Math.round(initialPair.current_stock));
  }, [metadataQuery.data, selectedStoreId]);

  const storePairs = useMemo(() => {
    if (!metadataQuery.data || selectedStoreId === 0) {
      return [];
    }
    return metadataQuery.data.pairs.filter(
      (p) => p.store_id === selectedStoreId
    );
  }, [metadataQuery.data, selectedStoreId]);

  const handleStoreChange = (newStoreId: number) => {
    setSelectedStoreId(newStoreId);
    const nextPairs =
      metadataQuery.data?.pairs.filter((p) => p.store_id === newStoreId) ?? [];
    if (nextPairs.length > 0) {
      const first = nextPairs[0];
      setSelectedSkuId(first.sku_id);
      setLeadTimeDays(first.supplier_lead_time_days);
      setCurrentStock(Math.round(first.current_stock));
    }
  };

  const handleSkuChange = (newSkuId: number) => {
    setSelectedSkuId(newSkuId);
    const pair = storePairs.find((p) => p.sku_id === newSkuId);
    if (pair) {
      setLeadTimeDays(pair.supplier_lead_time_days);
      setCurrentStock(Math.round(pair.current_stock));
    }
  };

  const handleTabKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
      event.preventDefault();
      const next: ActiveView =
        activeView === "simulator" ? "audit" : "simulator";
      setActiveView(next);
      if (next === "simulator") {
        simulatorTabRef.current?.focus();
      } else {
        auditTabRef.current?.focus();
      }
    }
  };

  const debouncedServiceLevel = useDebouncedValue(serviceLevel, 150);
  const debouncedLeadTime = useDebouncedValue(leadTimeDays, 150);
  const debouncedStock = useDebouncedValue(currentStock, 150);

  const optimizeQuery = useQuery({
    queryKey: [
      "optimize-reorder",
      selectedStoreId,
      selectedSkuId,
      debouncedServiceLevel,
      debouncedLeadTime,
      debouncedStock,
    ],
    queryFn: () =>
      postOptimizeReorder({
        store_id: selectedStoreId,
        sku_id: selectedSkuId,
        horizon_days: 7,
        service_level: debouncedServiceLevel,
        lead_time_override: debouncedLeadTime,
        current_stock: debouncedStock,
      }),
    enabled: selectedStoreId > 0 && selectedSkuId > 0,
    placeholderData: (previous) => previous,
  });

  if (metadataQuery.isLoading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-50 p-8 text-sm text-slate-600">
        Loading store and SKU metadata from FastAPI...
      </div>
    );
  }

  if (metadataQuery.isError) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-50 p-8">
        <div className="max-w-md rounded-xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-900 shadow-xs">
          <div className="flex items-center gap-2 font-semibold">
            <AlertCircle className="h-4 w-4 text-rose-600" />
            <span>Unable to connect to the forecasting API</span>
          </div>
          <p className="mt-2 text-xs text-rose-800">
            {metadataQuery.error instanceof Error
              ? metadataQuery.error.message
              : "Verify that FastAPI is running on port 8000."}
          </p>
        </div>
      </div>
    );
  }

  const meta = metadataQuery.data;
  const opt = optimizeQuery.data;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Layered Top Header & Segmented View Switcher */}
      <header className="sticky top-0 z-20 border-b border-slate-200/80 bg-white/95 backdrop-blur-xs">
        <div className="mx-auto max-w-[1600px] px-5 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-xs">
              <Boxes className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <h1 className="text-sm sm:text-base font-bold tracking-tight text-slate-900 truncate">
                Retail Demand Forecasting &amp; Inventory Optimisation Engine
              </h1>
              <p className="text-xs text-slate-500 truncate">
                Corporación Favorita · Global Tweedie LightGBM (H=7) + Perishability-Aware OR Engine
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div
              role="tablist"
              aria-label="Workspace views"
              onKeyDown={handleTabKeyDown}
              className="view-tablist"
            >
              <button
                ref={simulatorTabRef}
                id="tab-simulator"
                type="button"
                role="tab"
                aria-selected={activeView === "simulator"}
                tabIndex={activeView === "simulator" ? 0 : -1}
                onClick={() => setActiveView("simulator")}
                className="view-tab"
              >
                <Sliders className="h-3.5 w-3.5" />
                <span>Replenishment Simulator</span>
              </button>
              <button
                ref={auditTabRef}
                id="tab-audit"
                type="button"
                role="tab"
                aria-selected={activeView === "audit"}
                tabIndex={activeView === "audit" ? 0 : -1}
                onClick={() => setActiveView("audit")}
                className="view-tab"
              >
                <BarChart3 className="h-3.5 w-3.5" />
                <span>60-Day Replay &amp; ML Audit</span>
              </button>
            </div>

            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-xs font-medium text-emerald-700">
              <Activity className="h-3.5 w-3.5" />
              Live API
            </span>
          </div>
        </div>
      </header>

      {/* Main Content Container */}
      <div className="mx-auto w-full max-w-[1600px] flex-1 p-5">
        {/* Layer 1: Replenishment Simulator */}
        <div
          role="tabpanel"
          aria-labelledby="tab-simulator"
          hidden={activeView !== "simulator"}
        >
          <div className="flex flex-col lg:flex-row gap-5 items-start">
            {meta && (
              <ControlSidebar
                stores={meta.stores}
                storePairs={storePairs}
                selectedStoreId={selectedStoreId}
                selectedSkuId={selectedSkuId}
                serviceLevel={serviceLevel}
                leadTimeDays={leadTimeDays}
                currentStock={currentStock}
                optimization={opt}
                isFetching={optimizeQuery.isFetching}
                onStoreChange={handleStoreChange}
                onSkuChange={handleSkuChange}
                onServiceLevelChange={setServiceLevel}
                onLeadTimeChange={setLeadTimeDays}
                onCurrentStockChange={setCurrentStock}
              />
            )}

            <main className="flex-1 min-w-0 w-full space-y-5">
              {optimizeQuery.isError && (
                <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
                  {optimizeQuery.error instanceof Error
                    ? optimizeQuery.error.message
                    : "Failed to optimize replenishment parameters."}
                </div>
              )}

              {opt ? (
                <>
                  {/* Active SKU Unit-Economics Ribbon */}
                  <section
                    aria-label="Active SKU Unit Economics"
                    className="rounded-xl border border-slate-200/80 bg-white px-4 py-3 shadow-xs flex flex-wrap items-center justify-between gap-3"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-xs font-semibold text-slate-900 font-numeric">
                        Store {opt.store_id} / SKU {opt.sku_id}
                      </span>
                      <span className="rounded-md bg-slate-100 border border-slate-200/80 px-2.5 py-0.5 text-xs font-medium text-slate-700">
                        {opt.family}
                      </span>
                      <span
                        className={`rounded-md px-2.5 py-0.5 text-xs font-medium ${
                          opt.perishable
                            ? "bg-amber-50 border border-amber-200 text-amber-800"
                            : "bg-indigo-50 border border-indigo-200 text-indigo-700"
                        }`}
                      >
                        {opt.perishable
                          ? "Perishable · 5d Shelf-Life Cap"
                          : "Non-Perishable"}
                      </span>
                    </div>

                    <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600">
                      <span>
                        Unit Cost{" "}
                        <strong className="font-numeric text-slate-900">
                          ${opt.unit_cost.toFixed(2)}
                        </strong>
                      </span>
                      <span>
                        Selling Price{" "}
                        <strong className="font-numeric text-slate-900">
                          ${opt.selling_price.toFixed(2)}
                        </strong>
                      </span>
                      <span>
                        Residual σ{" "}
                        <strong className="font-numeric text-slate-900">
                          {opt.residual_std.toFixed(2)}
                        </strong>
                      </span>
                    </div>
                  </section>

                  {/* 4-Card Hero Policy KPI Row */}
                  <section
                    aria-label="Replenishment Policy KPIs"
                    className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4"
                  >
                    <div className="rounded-xl border border-slate-200/80 bg-white p-4 shadow-xs">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-medium text-slate-500">
                          Reorder Point (ROP)
                        </span>
                        <TrendingUp className="h-4 w-4 text-amber-600" />
                      </div>
                      <div className="mt-2 flex items-baseline gap-1.5">
                        <span className="text-2xl font-bold font-numeric text-slate-900">
                          {opt.reorder_point.toFixed(1)}
                        </span>
                        <span className="text-xs text-slate-500">units</span>
                      </div>
                      <p className="mt-1 text-xs text-slate-500 font-numeric">
                        Trigger threshold (LT + SS)
                      </p>
                    </div>

                    <div className="rounded-xl border border-slate-200/80 bg-white p-4 shadow-xs">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-medium text-slate-500">
                          Safety Stock
                        </span>
                        <Shield className="h-4 w-4 text-emerald-600" />
                      </div>
                      <div className="mt-2 flex items-baseline gap-1.5">
                        <span className="text-2xl font-bold font-numeric text-emerald-600">
                          {opt.safety_stock.toFixed(1)}
                        </span>
                        <span className="text-xs text-slate-500">units</span>
                      </div>
                      <p className="mt-1 text-xs text-slate-500 font-numeric">
                        Buffer at Z = {opt.z_score.toFixed(2)} ({(opt.service_level * 100).toFixed(1)}%)
                      </p>
                    </div>

                    <div className="rounded-xl border border-slate-200/80 bg-white p-4 shadow-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-medium text-slate-500">
                          EOQ Batch Size
                        </span>
                        <Package className="h-4 w-4 text-indigo-600 shrink-0" />
                      </div>
                      <div className="mt-2 flex items-baseline gap-1.5">
                        <span className="text-2xl font-bold font-numeric text-indigo-600">
                          {opt.eoq.toFixed(1)}
                        </span>
                        <span className="text-xs text-slate-500">units</span>
                      </div>
                      <div className="mt-1">
                        {opt.perishability_capped ? (
                          <span className="inline-flex items-center rounded-md bg-amber-50 border border-amber-200 px-1.5 py-0.5 text-[11px] font-medium text-amber-800">
                            5d shelf-life capped
                          </span>
                        ) : (
                          <span className="text-xs text-slate-500 font-numeric">
                            Order cost ${opt.ordering_cost.toFixed(2)}
                          </span>
                        )}
                      </div>
                    </div>

                    <div className="rounded-xl border border-slate-200/80 bg-white p-4 shadow-xs">
                      <div className="flex items-center justify-between">
                        <span className="text-xs font-medium text-slate-500">
                          Lead-Time Demand
                        </span>
                        <Clock className="h-4 w-4 text-slate-500" />
                      </div>
                      <div className="mt-2 flex items-baseline gap-1.5">
                        <span className="text-2xl font-bold font-numeric text-slate-900">
                          {opt.lead_time_demand.toFixed(1)}
                        </span>
                        <span className="text-xs text-slate-500">
                          over {opt.lead_time_days}d
                        </span>
                      </div>
                      <p className="mt-1 text-xs text-slate-500 font-numeric">
                        Mean daily forecast: {opt.forecast_daily_mean.toFixed(2)}/d
                      </p>
                    </div>
                  </section>

                  {/* De-Cluttered Primary Chart Row */}
                  <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
                    <ForecastThresholdChart data={opt} />
                    <CostTradeoffChart
                      data={opt}
                      activeServiceLevel={serviceLevel}
                    />
                  </div>
                </>
              ) : (
                <div className="rounded-xl border border-slate-200/80 bg-white p-10 text-center text-xs text-slate-500 shadow-xs">
                  Computing LightGBM forecast and OR cost frontier...
                </div>
              )}
            </main>
          </div>
        </div>

        {/* Layer 2: 60-Day Replay & ML Audit */}
        <div
          role="tabpanel"
          aria-labelledby="tab-audit"
          hidden={activeView !== "audit"}
        >
          {backtestQuery.data ? (
            <BacktestAndShapPanel data={backtestQuery.data} />
          ) : (
            <div className="rounded-xl border border-slate-200/80 bg-white p-10 text-center text-xs text-slate-500 shadow-xs flex items-center justify-center gap-2">
              <Layers className="h-4 w-4 text-indigo-600" />
              <span>Loading 60-day financial replay and ML audit...</span>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <DashboardWorkspace />
    </QueryClientProvider>
  );
}

export default App;
