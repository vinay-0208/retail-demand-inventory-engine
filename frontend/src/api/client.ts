import { useEffect, useState } from "react";
import type {
  BacktestSummaryResponse,
  MetadataResponse,
  OptimizeReorderRequest,
  OptimizeReorderResponse,
} from "../types/inventory";

const API_BASE_URL = (
  import.meta.env?.VITE_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/+$/, "");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let message = `API request failed with HTTP ${response.status}`;
    try {
      const errBody = await response.json();
      if (errBody?.error?.message) {
        message = String(errBody.error.message);
      }
    } catch {
      // Preserve HTTP status fallback message
    }
    throw new Error(message);
  }

  return (await response.json()) as T;
}

export function fetchMetadata(): Promise<MetadataResponse> {
  return requestJson<MetadataResponse>("/metadata");
}

export function fetchBacktestSummary(): Promise<BacktestSummaryResponse> {
  return requestJson<BacktestSummaryResponse>("/backtest-summary");
}

export function postOptimizeReorder(
  payload: OptimizeReorderRequest
): Promise<OptimizeReorderResponse> {
  return requestJson<OptimizeReorderResponse>("/optimize-reorder", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

/**
 * Debounce high-frequency slider drags (default 150ms) so charts update smoothly
 * without flooding POST /optimize-reorder.
 */
export function useDebouncedValue<T>(value: T, delayMs = 150): T {
  const [debounced, setDebounced] = useState<T>(value);

  useEffect(() => {
    const timer = window.setTimeout(() => setDebounced(value), delayMs);
    return () => window.clearTimeout(timer);
  }, [value, delayMs]);

  return debounced;
}

const FORMULA_PREFIXES = new Set(["=", "+", "-", "@"]);

/**
 * Sanitize a CSV cell to prevent spreadsheet formula injection (CSV/DDE injection).
 * Any cell beginning with =, +, -, or @ (even after leading whitespace) is prefixed
 * with a single quote (') before RFC-4180 quoting.
 */
export function sanitizeCsvCell(raw: string | number | boolean | null | undefined): string {
  if (raw === null || raw === undefined) {
    return "";
  }
  const str = String(raw);
  const trimmedStart = str.trimStart();
  const safe =
    trimmedStart.length > 0 && FORMULA_PREFIXES.has(trimmedStart[0])
      ? `'${str}`
      : str;

  if (/[",\r\n]/.test(safe)) {
    return `"${safe.replace(/"/g, '""')}"`;
  }
  return safe;
}

export function buildSafeCsv(
  headers: string[],
  rows: Array<Array<string | number | boolean | null | undefined>>
): string {
  const headerLine = headers.map((h) => sanitizeCsvCell(h)).join(",");
  const bodyLines = rows.map((row) =>
    row.map((cell) => sanitizeCsvCell(cell)).join(",")
  );
  return [headerLine, ...bodyLines].join("\r\n");
}

export function downloadReplenishmentCsv(data: OptimizeReorderResponse): void {
  const headers = [
    "store_id",
    "sku_id",
    "family",
    "perishable",
    "service_level",
    "lead_time_days",
    "current_stock",
    "safety_stock",
    "reorder_point",
    "eoq",
    "perishability_capped",
    "order_triggered",
    "advisory_order_qty",
    "forecast_date",
    "predicted_demand",
  ];

  const rows = data.forecast.map((pt) => [
    data.store_id,
    data.sku_id,
    data.family,
    data.perishable,
    data.service_level,
    data.lead_time_days,
    data.current_stock,
    data.safety_stock,
    data.reorder_point,
    data.eoq,
    data.perishability_capped,
    data.order_triggered,
    data.advisory_order_qty,
    pt.date,
    pt.predicted_demand,
  ]);

  const csvContent = buildSafeCsv(headers, rows);
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `replenishment_store_${data.store_id}_sku_${data.sku_id}.csv`;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}
