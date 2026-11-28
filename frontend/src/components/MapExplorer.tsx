import { useEffect, useState } from "react";
import {
  MapContainer,
  TileLayer,
  GeoJSON,
  ImageOverlay,
  CircleMarker,
  Popup,
} from "react-leaflet";
import type { ChangeDetectionRecord } from "../api/client";
import { api } from "../api/client";
import { Layers, SplitSquareHorizontal, AlertTriangle } from "lucide-react";

interface MapExplorerProps {
  cityId: string;
  boundary: GeoJSON.FeatureCollection | null;
  availableYears: number[];
  latestChange: ChangeDetectionRecord | null;
}

export function MapExplorer({
  cityId,
  boundary,
  availableYears,
  latestChange,
}: MapExplorerProps) {
  const [selectedYear, setSelectedYear] = useState<number>(
    availableYears[availableYears.length - 1] ?? 2025
  );
  const [compareYear, setCompareYear] = useState<number>(availableYears[0] ?? 2018);
  const [sideBySide, setSideBySide] = useState(false);

  const [showBoundary, setShowBoundary] = useState(true);
  const [showLandcover, setShowLandcover] = useState(true);
  const [showChangeOverlay, setShowChangeOverlay] = useState(false);
  const [showHotspots, setShowHotspots] = useState(true);
  const [overlayOpacity, setOverlayOpacity] = useState(0.72);
  const [basemap, setBasemap] = useState<"dark" | "streets" | "satellite">("dark");

  const [layerPrimary, setLayerPrimary] = useState<{
    image_url: string;
    bounds: [[number, number], [number, number]];
  } | null>(null);
  const [layerCompare, setLayerCompare] = useState<{
    image_url: string;
    bounds: [[number, number], [number, number]];
  } | null>(null);
  const [changeLayer, setChangeLayer] = useState<{
    image_url: string;
    bounds: [[number, number], [number, number]];
  } | null>(null);

  useEffect(() => {
    if (availableYears.length > 0 && !availableYears.includes(selectedYear)) {
      setSelectedYear(availableYears[availableYears.length - 1]);
    }
  }, [availableYears]);

  useEffect(() => {
    let active = true;
    api
      .getLandcoverLayer(cityId, selectedYear)
      .then((res) => active && setLayerPrimary(res))
      .catch(() => active && setLayerPrimary(null));
    return () => {
      active = false;
    };
  }, [cityId, selectedYear]);

  useEffect(() => {
    if (!sideBySide) return;
    let active = true;
    api
      .getLandcoverLayer(cityId, compareYear)
      .then((res) => active && setLayerCompare(res))
      .catch(() => active && setLayerCompare(null));
    return () => {
      active = false;
    };
  }, [cityId, compareYear, sideBySide]);

  useEffect(() => {
    if (!latestChange) {
      setChangeLayer(null);
      return;
    }
    let active = true;
    api
      .getChangeLayer(cityId, latestChange.year_t1, latestChange.year_t2)
      .then((res) => active && setChangeLayer(res))
      .catch(() => active && setChangeLayer(null));
    return () => {
      active = false;
    };
  }, [cityId, latestChange]);

  const tileUrl =
    basemap === "satellite"
      ? "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
      : basemap === "streets"
      ? "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
      : "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}";

  const renderMap = (
    overlay: { image_url: string; bounds: [[number, number], [number, number]] } | null,
    yearLabel: number
  ) => (
    <div className="relative h-[560px] w-full rounded-xl overflow-hidden border border-slate-800 bg-[#0B1222]">
      <div className="absolute top-3 left-14 z-[1000] bg-slate-900/90 backdrop-blur px-3 py-1 rounded-md border border-slate-700 text-xs font-semibold text-emerald-400">
        Year: {yearLabel}
      </div>
      <MapContainer
        center={[31.46, 74.34]}
        zoom={11}
        className="h-full w-full"
        scrollWheelZoom={true}
      >
        <TileLayer url={tileUrl} attribution="&copy; Esri / OpenStreetMap" />
        {basemap === "dark" && (
          <TileLayer
            url="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}"
            opacity={0.75}
          />
        )}
        {showBoundary && boundary && (
          <GeoJSON
            data={boundary}
            style={{
              color: "#10B981",
              weight: 2.5,
              fillColor: "#10B981",
              fillOpacity: 0.03,
            }}
          />
        )}
        {showLandcover && overlay && (
          <ImageOverlay url={`${overlay.image_url}?v=2`} bounds={overlay.bounds} opacity={overlayOpacity} />
        )}
        {!sideBySide && showChangeOverlay && changeLayer && (
          <ImageOverlay url={`${changeLayer.image_url}?v=2`} bounds={changeLayer.bounds} opacity={0.85} />
        )}
        {!sideBySide &&
          showHotspots &&
          latestChange?.summary?.hotspots?.map((h, idx) => (
            <CircleMarker
              key={idx}
              center={[h.lat, h.lon]}
              radius={6}
              pathOptions={{
                color: "#F97316",
                fillColor: "#EF4444",
                fillOpacity: 0.85,
                weight: 1.5,
              }}
            >
              <Popup>
                <div className="text-slate-900 text-xs space-y-1 min-w-[190px]">
                  <div className="font-bold text-sm text-slate-950">Detected Expansion Region</div>
                  <div>
                    <span className="font-semibold">Coordinates:</span> {h.lat}, {h.lon}
                  </div>
                  <div>
                    <span className="font-semibold">Previous ({latestChange.year_t1}):</span>{" "}
                    {h.previous_class}
                  </div>
                  <div>
                    <span className="font-semibold">Current ({latestChange.year_t2}):</span>{" "}
                    {h.current_class}
                  </div>
                  <div>
                    <span className="font-semibold">Confidence Threshold:</span>{" "}
                    {(latestChange.confidence_threshold * 100).toFixed(0)}%
                  </div>
                  <div className="text-[11px] text-amber-700 pt-1 border-t border-slate-200">
                    Estimated from Sentinel-2 ViT classification; subject to seasonal &amp; sensor
                    uncertainty.
                  </div>
                </div>
              </Popup>
            </CircleMarker>
          ))}
      </MapContainer>
    </div>
  );

  return (
    <div className="space-y-4">
      {/* Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 bg-[#0B1222] border border-slate-800 rounded-xl p-4">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <Layers className="w-4 h-4 text-emerald-400" />
            <span>Primary Year:</span>
          </div>
          <div className="flex gap-1.5">
            {[2018, 2020, 2023, 2025, 2026].map((yr) => {
              const hasData = availableYears.includes(yr);
              return (
                <button
                  key={yr}
                  onClick={() => setSelectedYear(yr)}
                  className={`px-2.5 py-1 rounded-md text-xs font-medium transition ${
                    selectedYear === yr
                      ? "bg-emerald-500 text-slate-950"
                      : hasData
                      ? "bg-slate-800 text-slate-200 hover:bg-slate-700"
                      : "bg-slate-900 text-slate-500 border border-slate-800"
                  }`}
                >
                  {yr}
                </button>
              );
            })}
          </div>

          <button
            onClick={() => setSideBySide(!sideBySide)}
            className={`ml-2 flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium border transition ${
              sideBySide
                ? "bg-blue-600/20 border-blue-500 text-blue-300"
                : "bg-slate-800 border-slate-700 text-slate-300 hover:bg-slate-700"
            }`}
          >
            <SplitSquareHorizontal className="w-3.5 h-3.5" />
            {sideBySide ? "Exit Side-by-Side" : "Before / After Compare"}
          </button>

          {sideBySide && (
            <select
              value={compareYear}
              onChange={(e) => setCompareYear(Number(e.target.value))}
              className="bg-slate-900 border border-slate-700 text-slate-200 text-xs rounded-md px-2 py-1.5"
            >
              {[2018, 2020, 2023, 2025, 2026].map((y) => (
                <option key={y} value={y}>
                  Baseline: {y}
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3 text-xs">
          <label className="flex items-center gap-1.5 cursor-pointer text-slate-300">
            <input
              type="checkbox"
              checked={showBoundary}
              onChange={(e) => setShowBoundary(e.target.checked)}
              className="accent-emerald-500"
            />
            District Boundary
          </label>
          <label className="flex items-center gap-1.5 cursor-pointer text-slate-300">
            <input
              type="checkbox"
              checked={showLandcover}
              onChange={(e) => setShowLandcover(e.target.checked)}
              className="accent-emerald-500"
            />
            Land-Cover Overlay
          </label>
          <label className="flex items-center gap-1.5 cursor-pointer text-slate-300">
            <input
              type="checkbox"
              checked={showChangeOverlay}
              onChange={(e) => setShowChangeOverlay(e.target.checked)}
              className="accent-emerald-500"
            />
            Change Layer
          </label>
          <label className="flex items-center gap-1.5 cursor-pointer text-slate-300">
            <input
              type="checkbox"
              checked={showHotspots}
              onChange={(e) => setShowHotspots(e.target.checked)}
              className="accent-emerald-500"
            />
            Hotspots
          </label>
          <div className="flex items-center gap-2 text-slate-300">
            <span>Opacity</span>
            <input
              type="range"
              min="0.15"
              max="1"
              step="0.05"
              value={overlayOpacity}
              onChange={(e) => setOverlayOpacity(Number(e.target.value))}
              className="w-20 accent-emerald-500"
            />
          </div>
          <select
            value={basemap}
            onChange={(e) => setBasemap(e.target.value as "dark" | "streets" | "satellite")}
            className="bg-slate-800 border border-slate-700 text-slate-200 rounded px-2.5 py-1 text-xs"
          >
            <option value="dark">Dark Basemap</option>
            <option value="streets">OpenStreetMap</option>
            <option value="satellite">Satellite Imagery</option>
          </select>
        </div>
      </div>

      {!layerPrimary && (
        <div className="flex items-center gap-2 text-xs text-amber-300 bg-amber-950/30 border border-amber-800/50 rounded-lg px-4 py-2.5">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>
            No classified land-cover raster overlay found for <b>{selectedYear}</b>. Showing verified
            administrative boundary only.
          </span>
        </div>
      )}

      {/* Map View */}
      <div className={sideBySide ? "grid grid-cols-1 lg:grid-cols-2 gap-4" : ""}>
        {sideBySide && renderMap(layerCompare, compareYear)}
        {renderMap(layerPrimary, selectedYear)}
      </div>

      {/* Legend */}
      <div className="flex flex-wrap items-center gap-4 bg-[#0B1222] border border-slate-800 rounded-xl px-4 py-3 text-xs text-slate-300">
        <span className="font-semibold text-slate-400">Legend:</span>
        {[
          { label: "Built-up", color: "bg-red-500" },
          { label: "Agricultural land", color: "bg-yellow-500" },
          { label: "Vegetation", color: "bg-green-500" },
          { label: "Bare land", color: "bg-stone-400" },
          { label: "Water", color: "bg-blue-500" },
          { label: "Agri → Built-up (Expansion)", color: "bg-orange-500" },
          { label: "Uncertain (Below Threshold)", color: "bg-slate-400" },
        ].map((item) => (
          <div key={item.label} className="flex items-center gap-1.5">
            <span className={`w-3 h-3 rounded-sm ${item.color}`} />
            <span>{item.label}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
