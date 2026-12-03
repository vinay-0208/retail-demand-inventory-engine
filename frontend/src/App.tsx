import { useEffect, useMemo, useState } from "react";
import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { Activity, AlertCircle, Boxes } from "lucide-react";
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

  // Initialize selectors cleanly once /metadata arrives
  useEffect(() => {
    const meta = metadataQuery.data;
    if (!meta || meta.pairs.length === 0 || selectedStoreId !== 0) {
      return;
    }
    const initialPair =
      meta.pairs.find((p) => p.perishable) ?? meta.pairs[0];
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

  // 150ms debounce on high-frequency interactive slider/input updates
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
      <div className="min-h-screen flex items-center justify-center p-8 text-sm text-[#4B5565]">
        Loading store and SKU metadata from FastAPI...
      </div>
    );
  }

  if (metadataQuery.isError) {
    return (
      <div className="min-h-screen flex items-center justify-center p-8">
        <div className="max-w-md rounded-lg border border-[#FCA5A5] bg-[#FEF2F2] p-5 text-sm text-[#991B1B]">
          <div className="flex items-center gap-2 font-semibold">
            <AlertCircle className="h-4 w-4" />
            <span>Unable to connect to the forecasting API</span>
          </div>
          <p className="mt-2 text-xs text-[#7F1D1D]">
            {metadataQuery.error instanceof Error
              ? metadataQuery.error.message
              : "Check that FastAPI is running on port 8000."}
          </p>
        </div>
      </div>
    );
  }

  const meta = metadataQuery.data;
  const opt = optimizeQuery.data;

  return (
    <div className="min-h-screen flex flex-col bg-[#F6F7F9]">
      {/* Top Executive Header */}
      <header className="border-b border-[#DCE1E8] bg-white px-5 py-3.5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-md bg-[#0E7490] text-white">
              <Boxes className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-[#141820]">
                Retail Demand Forecasting &amp; Inventory Optimisation Engine
              </h1>
              <p className="text-xs text-[#4B5565]">
                Corporación Favorita real data · Global Tweedie LightGBM (H=7) + Perishability-Aware OR Policy
              </p>
            </div>
          </div>

          {opt && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="rounded-md border border-[#E2E8F0] bg-[#F8FAFC] px-2.5 py-1 font-medium text-[#334155]">
                {opt.family}
              </span>
              <span
                className={`rounded-md px-2.5 py-1 font-medium ${
                  opt.perishable
                    ? "bg-[#FEF3C7] text-[#92400E]"
                    : "bg-[#E0F2FE] text-[#075985]"
                }`}
              >
                {opt.perishable ? "Perishable (5d cap)" : "Non-perishable"}
              </span>
              <span className="rounded-md border border-[#E2E8F0] bg-[#F8FAFC] px-2.5 py-1 font-numeric text-[#334155]">
                Cost ${opt.unit_cost.toFixed(2)} / Price ${opt.selling_price.toFixed(2)}
              </span>
              <span className="inline-flex items-center gap-1.5 rounded-md bg-[#ECFDF5] px-2.5 py-1 font-medium text-[#166534]">
                <Activity className="h-3.5 w-3.5" />
                Live API
              </span>
            </div>
          )}
        </div>
      </header>

      {/* Main Split Layout: Persistent Control Sidebar + Charts & Backtest Panel */}
      <div className="flex-1 flex flex-col lg:flex-row">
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

        <main className="flex-1 p-5 space-y-5 min-w-0">
          {optimizeQuery.isError && (
            <div className="rounded-md border border-[#FCA5A5] bg-[#FEF2F2] px-4 py-3 text-xs text-[#991B1B]">
              {optimizeQuery.error instanceof Error
                ? optimizeQuery.error.message
                : "Failed to optimize replenishment parameters."}
            </div>
          )}

          {opt ? (
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
              <ForecastThresholdChart data={opt} />
              <CostTradeoffChart data={opt} activeServiceLevel={serviceLevel} />
            </div>
          ) : (
            <div className="rounded-lg border border-[#DCE1E8] bg-white p-8 text-center text-xs text-[#64748B]">
              Computing LightGBM forecast and OR cost curve...
            </div>
          )}

          {backtestQuery.data && (
            <BacktestAndShapPanel data={backtestQuery.data} />
          )}
        </main>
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
