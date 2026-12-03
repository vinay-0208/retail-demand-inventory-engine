export interface StoreInfo {
  store_id: number;
  city: string;
  state: string;
  store_type: string;
  cluster: number;
}

export interface PairMetadata {
  store_id: number;
  sku_id: number;
  family: string;
  perishable: boolean;
  unit_cost: number;
  selling_price: number;
  holding_cost_rate: number;
  current_stock: number;
  supplier_lead_time_days: number;
  ordering_cost: number;
}

export interface MetadataResponse {
  store_count: number;
  pair_count: number;
  stores: StoreInfo[];
  families: string[];
  pairs: PairMetadata[];
}

export interface HistoricalPoint {
  date: string;
  units_sold: number;
  adjusted_demand: number;
  on_promotion: boolean;
}

export interface ForecastPoint {
  date: string;
  predicted_demand: number;
}

export interface CostCurvePoint {
  service_level: number;
  z_score: number;
  safety_stock: number;
  reorder_point: number;
  annual_holding_cost: number;
  annual_ordering_cost: number;
  expected_stockout_penalty_cost: number;
  total_annual_cost: number;
}

export interface OptimizeReorderRequest {
  store_id: number;
  sku_id: number;
  horizon_days: number;
  service_level: number;
  lead_time_override?: number;
  current_stock?: number;
}

export interface OptimizeReorderResponse {
  store_id: number;
  sku_id: number;
  family: string;
  perishable: boolean;
  unit_cost: number;
  selling_price: number;
  holding_cost_rate: number;
  ordering_cost: number;
  service_level: number;
  z_score: number;
  lead_time_days: number;
  current_stock: number;
  forecast_daily_mean: number;
  lead_time_demand: number;
  safety_stock: number;
  reorder_point: number;
  eoq: number;
  perishability_capped: boolean;
  order_triggered: boolean;
  advisory_order_qty: number;
  annual_holding_cost: number;
  annual_ordering_cost: number;
  expected_stockout_penalty_cost: number;
  total_annual_cost: number;
  residual_std: number;
  historical_max_30: number;
  historical_30d: HistoricalPoint[];
  forecast: ForecastPoint[];
  cost_tradeoff_curve: CostCurvePoint[];
}

export interface ShapFeatureItem {
  rank: number;
  feature: string;
  mean_abs_shap: number;
  importance_share_pct: number;
}

export interface ModelTierMetric {
  mean_wape: number;
  mean_mae: number;
}

export interface ModelSummaryMetric {
  mean_wape: number;
  mean_mae: number;
  by_velocity_tier: Record<string, ModelTierMetric>;
}

export interface BacktestPolicySummary {
  achieved_fill_rate_pct: number;
  stockout_days: number;
  stockout_units: number;
  spoiled_units: number;
  avg_on_hand_value_usd: number;
  holding_cost_usd: number;
  ordering_cost_usd: number;
  stockout_penalty_usd: number;
  spoilage_cost_usd: number;
  total_cost_usd: number;
}

export interface BacktestSummaryResponse {
  backtest_summary: {
    status: string;
    window_start: string;
    window_end: string;
    simulation_days: number;
    simulated_pairs: number;
    service_level: number;
    static_cover_days: number;
    perishable_shelf_life_days: number;
    holdout_forecast_accuracy: {
      lgbm_wape: number;
      lgbm_mae: number;
      seasonal_naive_wape: number;
    };
    static_baseline: BacktestPolicySummary;
    ml_or_policy: BacktestPolicySummary;
    financial_impact: {
      stockout_days_prevented: number;
      stockout_day_reduction_pct: number;
      working_capital_freed_usd: number;
      avoided_lost_margin_usd: number;
      avoided_spoilage_usd: number;
      net_working_capital_saved_usd: number;
      total_cost_saved_usd: number;
      total_cost_reduction_pct: number;
    };
    peak_ram_mb: number;
  };
  model_benchmark: {
    train_max_date: string;
    holdout_start_date: string;
    holdout_end_date: string;
    wape_reduction_vs_seasonal_naive_pct: number;
    wape_reduction_vs_moving_avg_14_pct: number;
    summary_by_model: Record<string, ModelSummaryMetric>;
  };
  shap_summary: {
    sample_rows: number;
    explainer: string;
    features: ShapFeatureItem[];
  };
}
