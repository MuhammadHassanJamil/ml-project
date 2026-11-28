import { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  Cpu,
  Download,
  FileText,
  GitCompare,
  Globe2,
  LayoutDashboard,
  Map as MapIcon,
  Settings,
  AlertCircle,
  CheckCircle2,
  Satellite,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  LineChart,
  Line,
  Legend,
} from "recharts";
import {
  api,
  type ChangeDetectionRecord,
  type ModelPerformanceRecord,
  type ReportRecord,
  type StudyArea,
  type YearsResponse,
} from "./api/client";
import { MapExplorer } from "./components/MapExplorer";

type NavTab =
  | "overview"
  | "map"
  | "expansion"
  | "comparison"
  | "reports"
  | "model"
  | "settings";

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>("overview");
  const [studyAreas, setStudyAreas] = useState<StudyArea[]>([]);
  const [cityId, setCityId] = useState("lahore_district");
  const [boundary, setBoundary] = useState<GeoJSON.FeatureCollection | null>(null);
  const [yearsInfo, setYearsInfo] = useState<YearsResponse | null>(null);
  const [changes, setChanges] = useState<ChangeDetectionRecord[]>([]);
  const [modelPerf, setModelPerf] = useState<ModelPerformanceRecord[]>([]);
  const [reports, setReports] = useState<ReportRecord[]>([]);
  const [satMeta, setSatMeta] = useState<any[]>([]);
  const [health, setHealth] = useState<{ status: string; database_backend: string } | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [compT1, setCompT1] = useState<number>(2018);
  const [compT2, setCompT2] = useState<number>(2025);
  const [confThresh, setConfThresh] = useState<number>(0.65);

  const loadAll = async () => {
    try {
      const [h, areas, yrs, cd, mp, reps, sm] = await Promise.all([
        api.getHealth(),
        api.getStudyAreas(),
        api.getYears(cityId),
        api.getChangeDetection(cityId),
        api.getModelPerformance(),
        api.getReports(cityId),
        api.getSatelliteMetadata(cityId),
      ]);
      setHealth(h);
      setStudyAreas(areas);
      setYearsInfo(yrs);
      setChanges(cd);
      setModelPerf(mp);
      setReports(reps);
      setSatMeta(sm);

      try {
        const b = await api.getBoundary(cityId);
        setBoundary(b);
      } catch {
        setBoundary(null);
      }
    } catch (err: any) {
      setErrorMsg(err.message || "Failed to connect to LandWatch AI backend.");
    }
  };

  useEffect(() => {
    loadAll();
  }, [cityId]);

  const currentArea = studyAreas.find((a) => a.id === cityId);
  const latestChange = changes[0] ?? null;
  const latestModel = modelPerf[0] ?? null;

  const handleRunComparison = async () => {
    setErrorMsg(null);
    setStatusMsg("Running pixel-by-pixel change detection...");
    try {
      await api.runChangeDetection(cityId, compT1, compT2, confThresh);
      setStatusMsg(`Change detection completed for ${compT1} → ${compT2}.`);
      await loadAll();
    } catch (err: any) {
      setStatusMsg(null);
      setErrorMsg(err.message);
    }
  };

  const handleGenerateReport = async () => {
    setErrorMsg(null);
    setStatusMsg("Generating PDF report...");
    try {
      const t1 = latestChange?.year_t1 ?? compT1;
      const t2 = latestChange?.year_t2 ?? compT2;
      await api.generateReport(cityId, t1, t2);
      setStatusMsg("PDF report generated and ready for download.");
      await loadAll();
    } catch (err: any) {
      setStatusMsg(null);
      setErrorMsg(err.message);
    }
  };

  const handleSyncLocalOutputs = async () => {
    setErrorMsg(null);
    setStatusMsg("Scanning local data/processed, ml/checkpoints, and reports...");
    try {
      const res = await api.syncLocalOutputs(cityId);
      setStatusMsg(
        `Sync complete — Classifications: ${res.classifications_synced?.length ?? 0}, ` +
          `Models: ${res.models_synced?.length ?? 0}, ` +
          `Changes: ${res.change_detections_synced?.length ?? 0}`
      );
      await loadAll();
    } catch (err: any) {
      setStatusMsg(null);
      setErrorMsg(err.message);
    }
  };

  const navItems: Array<{ id: NavTab; label: string; icon: any }> = [
    { id: "overview", label: "Overview", icon: LayoutDashboard },
    { id: "map", label: "Map Explorer", icon: MapIcon },
    { id: "expansion", label: "Urban Expansion", icon: BarChart3 },
    { id: "comparison", label: "Historical Comparison", icon: GitCompare },
    { id: "reports", label: "Reports", icon: FileText },
    { id: "model", label: "Model Performance", icon: Cpu },
    { id: "settings", label: "Settings", icon: Settings },
  ];

  const conversionChartData = latestChange
    ? Object.entries(latestChange.summary.conversions_to_built_up_km2).map(([k, v]) => ({
        name: k.replace(" -> Built-up", ""),
        km2: v,
      }))
    : [];

  const zoneChartData = latestChange
    ? Object.entries(latestChange.summary.zone_expansion_km2).map(([zone, km2]) => ({
        zone,
        km2,
      }))
    : [];

  return (
    <div className="min-h-screen flex bg-[#060B16] text-slate-100">
      {/* Sidebar */}
      <aside className="w-64 shrink-0 bg-[#0B1222] border-r border-slate-800/80 flex flex-col justify-between">
        <div>
          <div className="p-5 border-b border-slate-800/80 flex items-center gap-3">
            <div className="w-9 h-9 rounded-lg bg-emerald-500/15 border border-emerald-500/40 flex items-center justify-center">
              <Globe2 className="w-5 h-5 text-emerald-400" />
            </div>
            <div>
              <div className="font-bold text-sm tracking-wide text-white">LandWatch AI</div>
              <div className="text-[11px] text-slate-400">Geospatial Intelligence</div>
            </div>
          </div>

          <nav className="p-3 space-y-1">
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition ${
                    active
                      ? "bg-blue-600/20 text-emerald-400 border border-blue-500/30"
                      : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                  {item.label}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="p-4 border-t border-slate-800/80 text-xs space-y-2">
          <div className="flex items-center justify-between text-slate-400">
            <span>Backend API</span>
            <span className="flex items-center gap-1 text-emerald-400">
              <CheckCircle2 className="w-3.5 h-3.5" />
              {health ? health.status.toUpperCase() : "CONNECTING"}
            </span>
          </div>
          <div className="flex items-center justify-between text-slate-400">
            <span>Spatial DB</span>
            <span className="text-slate-200 uppercase">{health?.database_backend ?? "—"}</span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto p-6 lg:p-8 space-y-6">
        {/* Header */}
        <header className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-800/80">
          <div>
            <h1 className="text-2xl font-bold text-white">
              {currentArea ? currentArea.name : "Lahore District"} — Urban Expansion Monitor
            </h1>
            <p className="text-sm text-slate-400">
              Sentinel-2 Surface Reflectance &amp; Vision Transformer (trained from scratch)
            </p>
          </div>
          <div className="flex items-center gap-3">
            <select
              value={cityId}
              onChange={(e) => setCityId(e.target.value)}
              className="bg-[#0B1222] border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-200"
            >
              {studyAreas.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name} ({a.admin_level})
                </option>
              ))}
            </select>
          </div>
        </header>

        {statusMsg && (
          <div className="bg-emerald-950/40 border border-emerald-700/50 text-emerald-300 px-4 py-2.5 rounded-lg text-sm">
            {statusMsg}
          </div>
        )}
        {errorMsg && (
          <div className="bg-red-950/40 border border-red-700/50 text-red-300 px-4 py-2.5 rounded-lg text-sm flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{errorMsg}</span>
          </div>
        )}

        {/* TAB: OVERVIEW */}
        {activeTab === "overview" && (
          <div className="space-y-6">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <StatCard
                label="Total Monitored Area"
                value={
                  currentArea?.geodesic_area_km2
                    ? `${currentArea.geodesic_area_km2.toFixed(2)} km²`
                    : "Boundary Missing"
                }
                sub={currentArea ? `${currentArea.storage_crs} / ${currentArea.area_crs}` : ""}
              />
              <StatCard
                label="Current Built-up Area"
                value={
                  latestChange
                    ? `${latestChange.summary.t2_class_areas_km2["Built-up"]} km²`
                    : "No Classification Yet"
                }
                sub={
                  latestChange
                    ? `${latestChange.summary.built_up_percentage_of_district}% of district (${latestChange.year_t2})`
                    : "Run ViT classification first"
                }
              />
              <StatCard
                label="Newly Developed Area"
                value={
                  latestChange ? `${latestChange.newly_built_up_km2} km²` : "No Comparison Yet"
                }
                sub={
                  latestChange
                    ? `${latestChange.year_t1} → ${latestChange.year_t2} (${
                        latestChange.urban_growth_percentage ?? "N/A"
                      }% growth)`
                    : "Run change detection"
                }
                accent
              />
              <StatCard
                label="Agricultural Net Change"
                value={
                  latestChange
                    ? `${latestChange.summary.agricultural_net_change_km2} km²`
                    : "—"
                }
                sub={
                  latestChange
                    ? `Veg: ${latestChange.summary.vegetation_net_change_km2} km² | Uncertain: ${latestChange.summary.uncertain_area_km2} km²`
                    : "Awaiting classified rasters"
                }
              />
            </div>

            {!latestChange && (
              <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-6 space-y-3">
                <div className="flex items-center gap-2 text-blue-300 font-semibold">
                  <Satellite className="w-5 h-5" />
                  No Processed Satellite Classifications Loaded Yet
                </div>
                <p className="text-sm text-slate-400">
                  LandWatch AI never displays fabricated statistics. Your verified{" "}
                  <b>Lahore District boundary</b> ({currentArea?.geodesic_area_km2.toFixed(2)} km²)
                  is loaded. To populate real urban expansion metrics:
                </p>
                <ol className="list-decimal list-inside text-sm text-slate-300 space-y-1">
                  <li>Acquire Sentinel-2 L2A composites via Google Earth Engine or Copernicus Data Space.</li>
                  <li>Extract patches &amp; review weak labels in the dataset preparation workflow.</li>
                  <li>Train the Vision Transformer from scratch and classify historical composites.</li>
                  <li>Run pixel-by-pixel change detection in the Historical Comparison tab.</li>
                </ol>
              </div>
            )}

            {latestChange && (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-5">
                  <h3 className="text-sm font-semibold text-slate-200 mb-4">
                    Land Converted to Built-up ({latestChange.year_t1} → {latestChange.year_t2})
                  </h3>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={conversionChartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                        <XAxis dataKey="name" stroke="#94A3B8" fontSize={12} />
                        <YAxis stroke="#94A3B8" fontSize={12} unit=" km²" />
                        <Tooltip
                          contentStyle={{ backgroundColor: "#0F172A", borderColor: "#334155" }}
                        />
                        <Bar dataKey="km2" fill="#10B981" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-5">
                  <h3 className="text-sm font-semibold text-slate-200 mb-4">
                    Urban Expansion by Geographical Zone (km²)
                  </h3>
                  <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={zoneChartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                        <XAxis dataKey="zone" stroke="#94A3B8" fontSize={12} />
                        <YAxis stroke="#94A3B8" fontSize={12} unit=" km²" />
                        <Tooltip
                          contentStyle={{ backgroundColor: "#0F172A", borderColor: "#334155" }}
                        />
                        <Bar dataKey="km2" fill="#3B82F6" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB: MAP EXPLORER */}
        {activeTab === "map" && (
          <MapExplorer
            cityId={cityId}
            boundary={boundary}
            availableYears={yearsInfo?.available_classified_years ?? []}
            latestChange={latestChange}
          />
        )}

        {/* TAB: URBAN EXPANSION */}
        {activeTab === "expansion" && (
          <div className="space-y-6">
            {latestChange ? (
              <>
                <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-5 overflow-x-auto">
                  <h3 className="text-sm font-semibold text-slate-200 mb-3">
                    Land-Cover Transition Matrix (km²) — {latestChange.year_t1} (rows) →{" "}
                    {latestChange.year_t2} (cols)
                  </h3>
                  <table className="w-full text-xs text-left border-collapse">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="py-2 px-3">From \ To</th>
                        {latestChange.summary.class_labels.map((l) => (
                          <th key={l} className="py-2 px-3">
                            {l}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {latestChange.summary.transition_matrix_km2.map((row, idx) => (
                        <tr key={idx} className="border-b border-slate-800/60">
                          <td className="py-2 px-3 font-medium text-slate-200">
                            {latestChange.summary.class_labels[idx]}
                          </td>
                          {row.map((val, cIdx) => (
                            <td key={cIdx} className="py-2 px-3 text-slate-300">
                              {val.toFixed(2)}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : (
              <EmptyState message="No urban expansion runs available yet. Run change detection in Historical Comparison." />
            )}
          </div>
        )}

        {/* TAB: HISTORICAL COMPARISON */}
        {activeTab === "comparison" && (
          <div className="space-y-6">
            <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-5 flex flex-wrap items-end gap-4">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Baseline Year (T1)</label>
                <input
                  type="number"
                  value={compT1}
                  onChange={(e) => setCompT1(Number(e.target.value))}
                  className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm w-28"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Target Year (T2)</label>
                <input
                  type="number"
                  value={compT2}
                  onChange={(e) => setCompT2(Number(e.target.value))}
                  className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm w-28"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Confidence Threshold</label>
                <input
                  type="number"
                  step="0.05"
                  min="0"
                  max="1"
                  value={confThresh}
                  onChange={(e) => setConfThresh(Number(e.target.value))}
                  className="bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-sm w-28"
                />
              </div>
              <button
                onClick={handleRunComparison}
                className="bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-2 rounded-lg text-sm transition"
              >
                Run Change Detection
              </button>
            </div>

            {changes.length > 0 ? (
              <div className="space-y-3">
                {changes.map((c) => (
                  <div
                    key={c.id}
                    className="bg-[#0B1222] border border-slate-800 rounded-xl p-4 flex flex-wrap justify-between items-center gap-4"
                  >
                    <div>
                      <div className="font-semibold text-white">
                        {c.year_t1} → {c.year_t2}
                      </div>
                      <div className="text-xs text-slate-400">
                        Confidence ≥ {(c.confidence_threshold * 100).toFixed(0)}% | Uncertain:{" "}
                        {c.summary.uncertain_area_km2} km²
                      </div>
                    </div>
                    <div className="flex gap-6 text-sm">
                      <div>
                        <div className="text-xs text-slate-400">Newly Built-up</div>
                        <div className="font-bold text-emerald-400">{c.newly_built_up_km2} km²</div>
                      </div>
                      <div>
                        <div className="text-xs text-slate-400">Urban Growth</div>
                        <div className="font-bold text-blue-400">
                          {c.urban_growth_percentage ?? "N/A"}%
                        </div>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState message="No historical comparisons computed yet." />
            )}
          </div>
        )}

        {/* TAB: REPORTS */}
        {activeTab === "reports" && (
          <div className="space-y-6">
            <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
              <div>
                <h3 className="font-semibold text-white">Generate Scientific PDF Report</h3>
                <p className="text-xs text-slate-400">
                  Includes study area metadata, satellite sources, transition matrix, ViT metrics,
                  and limitations.
                </p>
              </div>
              <button
                onClick={handleGenerateReport}
                className="bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-2 rounded-lg text-sm transition"
              >
                Generate PDF ({latestChange ? `${latestChange.year_t1}–${latestChange.year_t2}` : `${compT1}–${compT2}`})
              </button>
            </div>

            {reports.length > 0 ? (
              <div className="space-y-2">
                {reports.map((r) => (
                  <div
                    key={r.id}
                    className="bg-[#0B1222] border border-slate-800 rounded-xl px-4 py-3 flex items-center justify-between"
                  >
                    <div className="text-sm">
                      <span className="font-medium text-white">
                        {r.study_area_id} ({r.year_t1}–{r.year_t2})
                      </span>
                      <span className="text-xs text-slate-400 ml-3">{r.created_at}</span>
                    </div>
                    <a
                      href={r.download_url}
                      className="flex items-center gap-1.5 text-xs font-medium bg-blue-600/20 text-blue-300 border border-blue-500/40 px-3 py-1.5 rounded-lg hover:bg-blue-600/30"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Download PDF
                    </a>
                  </div>
                ))}
              </div>
            ) : (
              <EmptyState message="No PDF reports generated yet." />
            )}
          </div>
        )}

        {/* TAB: MODEL PERFORMANCE */}
        {activeTab === "model" && (
          <div className="space-y-6">
            {latestModel ? (
              <>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                  <StatCard label="Test Accuracy" value={`${(latestModel.accuracy * 100).toFixed(2)}%`} sub={latestModel.model_name} />
                  <StatCard label="Macro Precision" value={`${(latestModel.macro_precision * 100).toFixed(2)}%`} sub="Unweighted across classes" />
                  <StatCard label="Macro Recall" value={`${(latestModel.macro_recall * 100).toFixed(2)}%`} sub="Unweighted across classes" />
                  <StatCard label="Macro F1" value={`${(latestModel.macro_f1 * 100).toFixed(2)}%`} sub={`Pretrained: ${latestModel.pretrained_weights_used ? "Yes" : "No (From Scratch)"}`} accent />
                </div>

                {latestModel.training_history.length > 0 && (
                  <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-5">
                    <h3 className="text-sm font-semibold text-slate-200 mb-4">
                      Training &amp; Validation Loss Curve
                    </h3>
                    <div className="h-64">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={latestModel.training_history}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                          <XAxis dataKey="epoch" stroke="#94A3B8" fontSize={12} />
                          <YAxis stroke="#94A3B8" fontSize={12} />
                          <Tooltip contentStyle={{ backgroundColor: "#0F172A", borderColor: "#334155" }} />
                          <Legend />
                          <Line type="monotone" dataKey="train_loss" stroke="#3B82F6" name="Train Loss" />
                          <Line type="monotone" dataKey="val_loss" stroke="#10B981" name="Val Loss" />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}

                <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-5 overflow-x-auto">
                  <h3 className="text-sm font-semibold text-slate-200 mb-3">Class-wise Performance</h3>
                  <table className="w-full text-xs text-left">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="py-2 px-3">Class</th>
                        <th className="py-2 px-3">Precision</th>
                        <th className="py-2 px-3">Recall</th>
                        <th className="py-2 px-3">F1 Score</th>
                        <th className="py-2 px-3">Support</th>
                      </tr>
                    </thead>
                    <tbody>
                      {latestModel.per_class.map((c) => (
                        <tr key={c.class_id} className="border-b border-slate-800/60">
                          <td className="py-2 px-3 font-medium text-white">{c.class_name}</td>
                          <td className="py-2 px-3">{c.precision}</td>
                          <td className="py-2 px-3">{c.recall}</td>
                          <td className="py-2 px-3 text-emerald-400">{c.f1}</td>
                          <td className="py-2 px-3">{c.support}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : (
              <EmptyState message="No ViT evaluation results recorded yet. Train the Vision Transformer from scratch and evaluate on a held-out spatial test split." />
            )}
          </div>
        )}

        {/* TAB: SETTINGS */}
        {activeTab === "settings" && (
          <div className="space-y-4">
            <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-5 flex flex-wrap items-center justify-between gap-4">
              <div>
                <h3 className="font-semibold text-white">Sync Colab / Local Pipeline Outputs</h3>
                <p className="text-xs text-slate-400">
                  Import extracted GeoTIFFs (<code>data/processed/</code>), trained ViT summaries (
                  <code>ml/checkpoints/</code>), and PDFs (<code>reports/</code>) into the dashboard.
                </p>
              </div>
              <button
                onClick={handleSyncLocalOutputs}
                className="bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold px-4 py-2 rounded-lg text-sm transition"
              >
                Sync Local Outputs
              </button>
            </div>
            <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-5 space-y-3">
              <h3 className="font-semibold text-white flex items-center gap-2">
                <Activity className="w-4 h-4 text-emerald-400" />
                Registered Satellite Composites ({satMeta.length})
              </h3>
              {satMeta.length === 0 ? (
                <p className="text-sm text-slate-400">
                  No satellite composites registered. Configure Google Earth Engine or Copernicus Data
                  Space credentials in <code>.env</code> or upload GeoTIFFs via{" "}
                  <code>POST /api/satellite/upload</code>.
                </p>
              ) : (
                <div className="space-y-2 text-xs">
                  {satMeta.map((s) => (
                    <div key={s.id} className="p-3 bg-slate-900 rounded-lg border border-slate-800">
                      <div className="font-semibold text-white">
                        Year {s.year} — {s.collection}
                      </div>
                      <div className="text-slate-400">
                        Scenes: {s.scene_count} | Missing: {s.missing_percent}% | File: {s.file_path}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

function StatCard({
  label,
  value,
  sub,
  accent = false,
}: {
  label: string;
  value: string;
  sub: string;
  accent?: boolean;
}) {
  return (
    <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-5 space-y-1">
      <div className="text-xs text-slate-400 font-medium">{label}</div>
      <div className={`text-2xl font-bold ${accent ? "text-emerald-400" : "text-white"}`}>
        {value}
      </div>
      <div className="text-xs text-slate-500">{sub}</div>
    </div>
  );
}

function EmptyState({ message }: { message: string }) {
  return (
    <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-8 text-center text-sm text-slate-400">
      {message}
    </div>
  );
}
