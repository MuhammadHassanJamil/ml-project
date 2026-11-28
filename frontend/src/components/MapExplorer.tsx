import { useEffect, useRef, useState } from "react";
import {
  MapContainer,
  TileLayer,
  GeoJSON,
  ImageOverlay,
  CircleMarker,
  Popup,
  useMapEvents,
} from "react-leaflet";
import type { ChangeDetectionRecord, InspectLocationResponse } from "../api/client";
import { api } from "../api/client";
import { Layers, SplitSquareHorizontal, AlertTriangle, Crosshair, Loader2, Maximize2, X } from "lucide-react";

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

  const [clickedPoint, setClickedPoint] = useState<[number, number] | null>(null);
  const [inspectLoading, setInspectLoading] = useState(false);
  const [inspectData, setInspectData] = useState<InspectLocationResponse | null>(null);
  const [enlargedImage, setEnlargedImage] = useState<{ url: string; title: string } | null>(null);
  const inspectSeqRef = useRef(0);

  const handleMapClick = async (lat: number, lon: number) => {
    const reqId = ++inspectSeqRef.current;
    setClickedPoint([lat, lon]);
    setInspectLoading(true);
    try {
      const cmp = sideBySide ? compareYear : undefined;
      const res = await api.inspectLocation(cityId, lat, lon, selectedYear, cmp);
      if (reqId === inspectSeqRef.current) {
        setInspectData(res);
      }
    } catch {
      if (reqId === inspectSeqRef.current) {
        setInspectData(null);
      }
    } finally {
      if (reqId === inspectSeqRef.current) {
        setInspectLoading(false);
      }
    }
  };

  useEffect(() => {
    if (clickedPoint) {
      handleMapClick(clickedPoint[0], clickedPoint[1]);
    }
  }, [selectedYear, compareYear, sideBySide]);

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
        <MapClickWatcher onClickPoint={handleMapClick} />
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
        {clickedPoint && (
          <CircleMarker
            center={clickedPoint}
            radius={7}
            pathOptions={{
              color: "#10B981",
              fillColor: "#34D399",
              fillOpacity: 0.9,
              weight: 2,
            }}
          />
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

      {/* Click-to-Inspect Satellite Imagery Panel */}
      <div className="bg-[#0B1222] border border-slate-800 rounded-xl p-5">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Crosshair className="w-4 h-4 text-emerald-400" />
            <span>Point Satellite Imagery &amp; Classification Inspector</span>
          </div>
          {inspectLoading && (
            <span className="flex items-center gap-1.5 text-xs text-emerald-400">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Loading Sentinel-2 RGB patch...
            </span>
          )}
        </div>

        {!clickedPoint && (
          <p className="text-xs text-slate-400">
            Click anywhere inside Lahore District on the map above to view the real Sentinel-2 true-color
            satellite image, spectral indices (NDVI, NDBI, MNDWI), and ViT classification for the selected year.
          </p>
        )}

        {inspectData && (
          <div className={`grid grid-cols-1 ${inspectData.comparison ? "md:grid-cols-2" : ""} gap-4`}>
            {[inspectData.primary, inspectData.comparison].filter(Boolean).map((item) => {
              if (!item) return null;
              return (
                <div
                  key={item.year}
                  className="bg-slate-900/70 border border-slate-800 rounded-lg p-4 flex flex-col sm:flex-row gap-4 items-start"
                >
                  {item.satellite?.rgb_data_url ? (
                    <div className="shrink-0 space-y-1.5 w-full sm:w-80 lg:w-96">
                      <div
                        onClick={() =>
                          setEnlargedImage({
                            url: item.satellite!.rgb_data_url,
                            title: `Sentinel-2 RGB (${item.year}) • ${item.lat}, ${item.lon} • ${item.landcover_class ?? ""}`,
                          })
                        }
                        className="relative group cursor-pointer"
                      >
                        <img
                          src={item.satellite.rgb_data_url}
                          alt={`Sentinel-2 ${item.year}`}
                          className="w-full aspect-square rounded-lg border border-slate-700 object-cover"
                        />
                        <div className="absolute bottom-2 right-2 bg-slate-900/80 text-slate-200 px-2 py-1 rounded text-[11px] flex items-center gap-1 opacity-80 group-hover:opacity-100">
                          <Maximize2 className="w-3 h-3" />
                          Enlarge
                        </div>
                      </div>
                      <div className="text-xs text-slate-400 text-center">
                        Sentinel-2 RGB ({item.year}) • ~{item.satellite.patch_km}×{item.satellite.patch_km} km
                      </div>
                    </div>
                  ) : (
                    <div className="w-full sm:w-80 lg:w-96 aspect-square shrink-0 rounded-lg border border-slate-800 bg-slate-950 flex items-center justify-center text-xs text-slate-500 text-center p-3">
                      {item.in_bounds
                        ? "Satellite RGB unavailable for this point"
                        : "Clicked outside Lahore District raster"}
                    </div>
                  )}

                  <div className="text-xs space-y-2 flex-1">
                    <div className="text-sm font-bold text-emerald-400">Year {item.year}</div>
                    <div>
                      <span className="text-slate-400">Coordinates:</span>{" "}
                      <span className="text-slate-200">{item.lat}, {item.lon}</span>
                    </div>
                    <div>
                      <span className="text-slate-400">Predicted Class:</span>{" "}
                      <span className="font-semibold text-white">
                        {item.landcover_class ?? "Outside boundary"}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-400">Confidence:</span>{" "}
                      <span className="text-slate-200">
                        {item.confidence !== null ? `${(item.confidence * 100).toFixed(1)}%` : "—"}
                        {item.is_uncertain && (
                          <span className="ml-2 text-amber-400">(Uncertain &lt; 65%)</span>
                        )}
                      </span>
                    </div>
                    {item.satellite && (
                      <div className="pt-2 border-t border-slate-800 grid grid-cols-3 gap-2">
                        <div>
                          <div className="text-slate-500">NDVI</div>
                          <div className="font-semibold text-emerald-300">{item.satellite.ndvi ?? "—"}</div>
                        </div>
                        <div>
                          <div className="text-slate-500">NDBI</div>
                          <div className="font-semibold text-orange-300">{item.satellite.ndbi ?? "—"}</div>
                        </div>
                        <div>
                          <div className="text-slate-500">MNDWI</div>
                          <div className="font-semibold text-sky-300">{item.satellite.mndwi ?? "—"}</div>
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {enlargedImage && (
        <div
          onClick={() => setEnlargedImage(null)}
          className="fixed inset-0 z-[2000] bg-black/80 backdrop-blur-sm flex items-center justify-center p-6"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="bg-[#0B1222] border border-slate-700 rounded-xl p-4 max-w-2xl w-full space-y-3"
          >
            <div className="flex items-center justify-between text-sm font-semibold text-white">
              <span>{enlargedImage.title}</span>
              <button
                onClick={() => setEnlargedImage(null)}
                className="p-1 rounded hover:bg-slate-800 text-slate-400 hover:text-white"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <img
              src={enlargedImage.url}
              alt={enlargedImage.title}
              className="w-full max-h-[75vh] object-contain rounded-lg border border-slate-800"
            />
          </div>
        </div>
      )}
    </div>
  );
}

function MapClickWatcher({ onClickPoint }: { onClickPoint: (lat: number, lon: number) => void }) {
  useMapEvents({
    click(e) {
      onClickPoint(e.latlng.lat, e.latlng.lng);
    },
  });
  return null;
}
