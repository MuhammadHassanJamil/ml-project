export interface StudyArea {
  id: string;
  name: string;
  province_or_state: string;
  country: string;
  admin_level: string;
  storage_crs: string;
  area_crs: string;
  geodesic_area_km2: number;
  boundary_exists: boolean;
  metadata: Record<string, any>;
}

export interface YearsResponse {
  study_area_id: string;
  target_years: number[];
  available_satellite_years: number[];
  available_classified_years: number[];
  years_detail: Array<{
    year: number;
    has_satellite: boolean;
    has_classification: boolean;
    is_demo: boolean;
  }>;
}

export interface ChangeDetectionRecord {
  id: number;
  study_area_id: string;
  year_t1: number;
  year_t2: number;
  confidence_threshold: number;
  newly_built_up_km2: number;
  urban_growth_percentage: number | null;
  summary: {
    total_monitored_km2: number;
    uncertain_area_km2: number;
    t1_class_areas_km2: Record<string, number>;
    t2_class_areas_km2: Record<string, number>;
    existing_built_up_km2: number;
    newly_built_up_km2: number;
    built_up_percentage_of_district: number;
    urban_growth_percentage: number | null;
    conversions_to_built_up_km2: Record<string, number>;
    agricultural_net_change_km2: number;
    vegetation_net_change_km2: number;
    water_net_change_km2: number;
    transition_matrix_km2: number[][];
    class_labels: string[];
    zone_expansion_km2: Record<string, number>;
    hotspots: Array<{
      lat: number;
      lon: number;
      previous_class: string;
      current_class: string;
    }>;
  };
  created_at: string;
}

export interface ModelPerformanceRecord {
  evaluation_id: number;
  model_name: string;
  architecture: string;
  pretrained_weights_used: boolean;
  vit_config: Record<string, any>;
  dataset_name: string;
  accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  confusion_matrix: number[][];
  per_class: Array<{
    class_id: number;
    class_name: string;
    precision: number;
    recall: number;
    f1: number;
    support: number;
  }>;
  training_history: Array<{
    epoch: number;
    train_loss: number;
    val_loss: number;
    val_accuracy: number;
    val_macro_f1: number;
  }>;
  created_at: string;
}

export interface ReportRecord {
  id: number;
  study_area_id: string;
  year_t1: number;
  year_t2: number;
  format: string;
  download_url: string;
  created_at: string;
}

export interface InspectLocationResponse {
  primary: {
    year: number;
    lat: number;
    lon: number;
    in_bounds: boolean;
    landcover_class: string | null;
    confidence: number | null;
    is_uncertain: boolean;
    satellite: {
      rgb_data_url: string;
      ndvi: number | null;
      ndbi: number | null;
      mndwi: number | null;
      patch_km: number;
    } | null;
  };
  comparison: InspectLocationResponse["primary"] | null;
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(body || `HTTP ${res.status}`);
  }
  return res.json();
}

export const api = {
  getHealth: () => fetchJson<{ status: string; app: string; database_backend: string }>("/api/health"),
  getStudyAreas: () => fetchJson<StudyArea[]>("/api/study-areas"),
  getBoundary: (cityId: string) => fetchJson<GeoJSON.FeatureCollection>(`/api/study-areas/${cityId}/boundary`),
  getYears: (cityId: string) => fetchJson<YearsResponse>(`/api/satellite/years?study_area_id=${cityId}`),
  getSatelliteMetadata: (cityId: string) =>
    fetchJson<any[]>(`/api/satellite/metadata?study_area_id=${cityId}`),
  getChangeDetection: (cityId: string) =>
    fetchJson<ChangeDetectionRecord[]>(`/api/change-detection?study_area_id=${cityId}`),
  runChangeDetection: (study_area_id: string, year_t1: number, year_t2: number, confidence_threshold: number) =>
    fetchJson<{ id: number; summary: ChangeDetectionRecord["summary"] }>("/api/change-detection/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ study_area_id, year_t1, year_t2, confidence_threshold }),
    }),
  getLandcoverLayer: (cityId: string, year: number) =>
    fetchJson<{ image_url: string; bounds: [[number, number], [number, number]]; year: number }>(
      `/api/layers/landcover/${year}?study_area_id=${cityId}`
    ),
  getChangeLayer: (cityId: string, t1: number, t2: number) =>
    fetchJson<{ image_url: string; bounds: [[number, number], [number, number]] }>(
      `/api/layers/change/${t1}/${t2}?study_area_id=${cityId}`
    ),
  getModelPerformance: () => fetchJson<ModelPerformanceRecord[]>("/api/models/performance"),
  getReports: (cityId: string) => fetchJson<ReportRecord[]>(`/api/reports?study_area_id=${cityId}`),
  generateReport: (study_area_id: string, year_t1: number, year_t2: number) =>
    fetchJson<{ id: number; download_url: string }>("/api/reports/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ study_area_id, year_t1, year_t2 }),
    }),
  acquireGEE: (study_area_id: string, year: number) =>
    fetchJson<any>("/api/satellite/acquire-gee", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ study_area_id, year }),
    }),
  syncLocalOutputs: (study_area_id: string) =>
    fetchJson<Record<string, any>>(`/api/system/sync-outputs?study_area_id=${study_area_id}`, {
      method: "POST",
    }),
  inspectLocation: (
    study_area_id: string,
    lat: number,
    lon: number,
    year: number,
    compare_year?: number
  ) => {
    const cmp = compare_year !== undefined ? `&compare_year=${compare_year}` : "";
    return fetchJson<InspectLocationResponse>(
      `/api/layers/inspect?study_area_id=${study_area_id}&lat=${lat}&lon=${lon}&year=${year}${cmp}`
    );
  },
};
