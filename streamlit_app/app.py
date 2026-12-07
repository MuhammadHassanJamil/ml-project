"""LandWatch AI — Streamlit Frontend (connects to FastAPI backend on Colab or localhost)."""

from __future__ import annotations

import base64
import os
import time
from typing import Any, Optional

import folium
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from streamlit_folium import st_folium

st.set_page_config(
    page_title="LandWatch AI — Urban Expansion Monitor",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #060B16; color: #F1F5F9; }
    section[data-testid="stSidebar"] { background-color: #0B1222; border-right: 1px solid #1E293B; }
    div[data-testid="stMetric"] {
        background-color: #0B1222;
        border: 1px solid #1E293B;
        padding: 14px 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


HF_BACKEND_DISCOVERY_URL = (
    "https://huggingface.co/datasets/MHASSAN178/landwatch-lahore-s2/resolve/main/backend_url.json"
)


def _fetch_colab_published_url() -> Optional[str]:
    try:
        r = requests.get(
            f"{HF_BACKEND_DISCOVERY_URL}?t={int(time.time())}",
            headers={"Cache-Control": "no-cache"},
            timeout=5,
        )
        if r.status_code == 200:
            url = str(r.json().get("backend_url", "")).strip().rstrip("/")
            if url.startswith("http"):
                return url
    except Exception:
        pass
    return None


def _default_backend_url() -> str:
    try:
        if "BACKEND_URL" in st.secrets:
            return str(st.secrets["BACKEND_URL"]).rstrip("/")
    except Exception:
        pass
    env_url = os.getenv("LANDWATCH_BACKEND_URL", "").strip().rstrip("/")
    if env_url:
        return env_url
    discovered = _fetch_colab_published_url()
    if discovered:
        return discovered
    return "http://127.0.0.1:8000"


if "backend_url" not in st.session_state:
    st.session_state.backend_url = _default_backend_url()
if "last_data_version" not in st.session_state:
    st.session_state.last_data_version = None
if "last_clicked" not in st.session_state:
    st.session_state.last_clicked = None
if "last_cmp_clicked" not in st.session_state:
    st.session_state.last_cmp_clicked = None
if "last_pri_clicked" not in st.session_state:
    st.session_state.last_pri_clicked = None
if "last_chosen_preset" not in st.session_state:
    st.session_state.last_chosen_preset = "Select sample location (optional)..."


@st.cache_data(ttl=60, show_spinner=False)
def cached_get(base_url: str, path: str, data_version: str) -> Any:
    r = requests.get(f"{base_url}{path}", timeout=25)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=15, show_spinner=False)
def cached_status(base_url: str, city_id: str) -> dict[str, Any]:
    r = requests.get(f"{base_url}/api/system/pipeline-status?study_area_id={city_id}", timeout=10)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=300, show_spinner=False)
def cached_inspect(base_url: str, path: str) -> Any:
    r = requests.get(f"{base_url}{path}", timeout=65)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=300, show_spinner=False)
def cached_overlay_data_url(base_url: str, image_path: str, data_version: str) -> str:
    """Fetch overlay PNG server-side with retries so browser <img> tags bypass tunnel limits."""
    url = f"{base_url}{image_path}?v={data_version}"
    headers = {"User-Agent": "LandWatch-Streamlit/1.0", "X-Pinggy-No-Screen": "true"}
    for _ in range(3):
        try:
            r = requests.get(url, headers=headers, timeout=25)
            if r.status_code == 200 and r.content.startswith(b"\x89PNG"):
                b64 = base64.b64encode(r.content).decode("ascii")
                return f"data:image/png;base64,{b64}"
        except Exception:
            pass
        time.sleep(0.4)
    return url


def api_get(path: str, data_version: str = "0", timeout: int = 25) -> Any:
    if data_version != "uncached":
        return cached_get(st.session_state.backend_url, path, data_version)
    r = requests.get(f"{st.session_state.backend_url}{path}", timeout=timeout)
    r.raise_for_status()
    return r.json()


def api_post(path: str, json_body: Optional[dict[str, Any]] = None, timeout: int = 120) -> Any:
    r = requests.post(f"{st.session_state.backend_url}{path}", json=json_body, timeout=timeout)
    r.raise_for_status()
    cached_get.clear()
    cached_status.clear()
    cached_overlay_data_url.clear()
    return r.json()


# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("## 🛰️ LandWatch AI")
    st.caption("Geospatial Intelligence • Sentinel-2 + ViT From Scratch")

    new_url = (
        st.text_input(
            "Backend API URL (Colab or Local)",
            value=st.session_state.backend_url,
            help="Paste your Google Colab Cloudflare URL (e.g. https://xxxx.trycloudflare.com)",
        )
        .strip()
        .rstrip("/")
    )
    if new_url and new_url != st.session_state.backend_url:
        st.session_state.backend_url = new_url
        st.session_state.last_data_version = None
        cached_get.clear()
        cached_status.clear()
        cached_inspect.clear()
        cached_overlay_data_url.clear()
        st.rerun()

    if st.button("Detect Latest Colab URL", use_container_width=True):
        found = _fetch_colab_published_url()
        if found:
            st.session_state.backend_url = found
            st.session_state.last_data_version = None
            cached_get.clear()
            cached_status.clear()
            cached_inspect.clear()
            cached_overlay_data_url.clear()
            st.rerun()
        else:
            st.warning("No published Colab URL found yet.")

    city_id = st.text_input("Study Area ID", value="lahore_district")

    col_sb1, col_sb2 = st.columns(2)
    with col_sb1:
        auto_poll = st.toggle("Auto-Sync", value=False, help="Poll backend every 20s for newly generated files")
    with col_sb2:
        if st.button("Sync Now", use_container_width=True):
            try:
                res = api_post(f"/api/system/sync-outputs?study_area_id={city_id}&force_refresh=true")
                st.session_state.last_data_version = res.get("data_version")
                st.rerun()
            except Exception as exc:
                st.error(f"Sync failed: {exc}")

    try:
        status = cached_status(st.session_state.backend_url, city_id)
        data_ver = str(status["data_version"])
        st.success(f"Backend Connected • v`{data_ver}`")
        st.caption(
            f"Satellites: {status['satellite_count']} | "
            f"Classified: {status['classification_count']} | "
            f"Changes: {status['change_detection_count']} | "
            f"Reports: {status['report_count']}"
        )
        if st.session_state.last_data_version is None:
            st.session_state.last_data_version = data_ver
    except Exception as exc:
        st.error("Backend unreachable")
        st.caption(str(exc))
        st.stop()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Map Explorer",
            "Urban Expansion",
            "Historical Comparison",
            "Model Performance",
            "Reports",
            "Backend Pipeline",
        ],
    )


# ---------------- Fetch Core Metadata (Cached by data_ver) ----------------
try:
    areas = api_get("/api/study-areas", data_ver)
    current_area = next((a for a in areas if a["id"] == city_id), None)
    years_info = api_get(f"/api/satellite/years?study_area_id={city_id}", data_ver)
    changes = api_get(f"/api/change-detection?study_area_id={city_id}", data_ver)
    model_perf = api_get("/api/models/performance", data_ver)
except Exception as exc:
    st.error(f"Error fetching data from backend ({st.session_state.backend_url}): {exc}")
    st.stop()

latest_change = changes[0] if changes else None
latest_model = model_perf[0] if model_perf else None
classified_years = years_info.get("available_classified_years", [])

st.title(f"{current_area['name'] if current_area else city_id} — Urban Expansion Monitor")
st.caption("Sentinel-2 Level-2A Surface Reflectance • Vision Transformer Trained From Scratch")


# ================= PAGE: OVERVIEW =================
if page == "Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Total Monitored Area",
        f"{current_area['geodesic_area_km2']:.2f} km²" if current_area else "N/A",
        f"{current_area['storage_crs']} / {current_area['area_crs']}" if current_area else "",
    )
    if latest_change:
        s = latest_change["summary"]
        c2.metric(
            f"Built-up ({latest_change['year_t2']})",
            f"{s['t2_class_areas_km2'].get('Built-up', 0)} km²",
            f"{s['built_up_percentage_of_district']}% of district",
        )
        c3.metric(
            "Newly Built-up",
            f"{latest_change['newly_built_up_km2']} km²",
            f"{latest_change['year_t1']} → {latest_change['year_t2']} ({latest_change['urban_growth_percentage']}%)",
        )
        c4.metric(
            "Agricultural Net Change",
            f"{s['agricultural_net_change_km2']} km²",
            f"Uncertain: {s['uncertain_area_km2']} km²",
        )

        col_l, col_r = st.columns(2)
        with col_l:
            conv_df = pd.DataFrame(
                [
                    {"Source Class": k.replace(" -> Built-up", ""), "Area (km²)": v}
                    for k, v in s["conversions_to_built_up_km2"].items()
                ]
            )
            fig1 = px.bar(
                conv_df,
                x="Source Class",
                y="Area (km²)",
                title=f"Land Converted to Built-up ({latest_change['year_t1']} → {latest_change['year_t2']})",
                color_discrete_sequence=["#10B981"],
                template="plotly_dark",
            )
            fig1.update_layout(paper_bgcolor="#0B1222", plot_bgcolor="#0B1222")
            st.plotly_chart(fig1, use_container_width=True)

        with col_r:
            zone_df = pd.DataFrame(
                [{"Zone": k, "Newly Built-up (km²)": v} for k, v in s["zone_expansion_km2"].items()]
            )
            fig2 = px.bar(
                zone_df,
                x="Zone",
                y="Newly Built-up (km²)",
                title="Urban Expansion by Geographical Zone (km²)",
                color_discrete_sequence=["#3B82F6"],
                template="plotly_dark",
            )
            fig2.update_layout(paper_bgcolor="#0B1222", plot_bgcolor="#0B1222")
            st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("No change-detection runs synced yet. Go to Historical Comparison or Backend Pipeline to run one.")


# ================= PAGE: MAP EXPLORER =================
elif page == "Map Explorer":
    try:
        boundary_gj = api_get(f"/api/study-areas/{city_id}/boundary", data_ver)
    except Exception:
        boundary_gj = None

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([2, 2, 2, 2])
    with ctrl1:
        sel_year = st.selectbox(
            "Primary Year",
            options=classified_years if classified_years else [2018, 2020, 2023, 2025, 2026],
            index=(len(classified_years) - 1) if classified_years else 0,
        )
    with ctrl2:
        basemap = st.selectbox("Basemap", ["Esri Dark Gray", "OpenStreetMap", "Esri Satellite"])
    with ctrl3:
        opacity = st.slider("Overlay Opacity", min_value=0.15, max_value=1.0, value=0.72, step=0.05)
    with ctrl4:
        show_change = st.checkbox("Show Change Layer", value=False)
        show_hotspots = st.checkbox("Show Hotspots", value=True)

    def _build_map(target_year: int) -> folium.Map:
        if basemap == "Esri Satellite":
            m = folium.Map(
                location=[31.46, 74.34],
                zoom_start=11,
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
                attr="Esri World Imagery",
            )
        elif basemap == "OpenStreetMap":
            m = folium.Map(location=[31.46, 74.34], zoom_start=11, tiles="OpenStreetMap")
        else:
            m = folium.Map(
                location=[31.46, 74.34],
                zoom_start=11,
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
                attr="Esri Dark Gray",
            )
            folium.TileLayer(
                tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
                attr="Esri Labels",
                overlay=True,
                opacity=0.75,
            ).add_to(m)

        if boundary_gj:
            folium.GeoJson(
                boundary_gj,
                name="District Boundary",
                style_function=lambda _: {
                    "color": "#10B981",
                    "weight": 2.5,
                    "fillColor": "#10B981",
                    "fillOpacity": 0.03,
                },
            ).add_to(m)

        try:
            ov = api_get(f"/api/layers/landcover/{target_year}?study_area_id={city_id}", data_ver)
            folium.raster_layers.ImageOverlay(
                image=cached_overlay_data_url(st.session_state.backend_url, ov["image_url"], data_ver),
                bounds=ov["bounds"],
                opacity=opacity,
                name=f"Land-Cover {target_year}",
            ).add_to(m)
        except Exception:
            pass

        if show_change and latest_change:
            try:
                cov = api_get(
                    f"/api/layers/change/{latest_change['year_t1']}/{latest_change['year_t2']}?study_area_id={city_id}",
                    data_ver,
                )
                folium.raster_layers.ImageOverlay(
                    image=cached_overlay_data_url(st.session_state.backend_url, cov["image_url"], data_ver),
                    bounds=cov["bounds"],
                    opacity=0.85,
                    name="Change Layer",
                ).add_to(m)
            except Exception:
                pass

        if show_hotspots and latest_change:
            for h in latest_change["summary"].get("hotspots", []):
                folium.CircleMarker(
                    location=[h["lat"], h["lon"]],
                    radius=5,
                    color="#F97316",
                    fill=True,
                    fill_color="#EF4444",
                    fill_opacity=0.85,
                    popup=f"{h['previous_class']} → {h['current_class']} ({h['lat']}, {h['lon']})",
                ).add_to(m)

        return m

    fg_pin = None
    if st.session_state.last_clicked:
        fg_pin = folium.FeatureGroup(name="Inspected Point")
        fg_pin.add_child(
            folium.CircleMarker(
                location=st.session_state.last_clicked,
                radius=7,
                color="#10B981",
                fill=True,
                fill_color="#34D399",
                fill_opacity=0.9,
            )
        )

    compare_mode = st.checkbox("Side-by-Side Before / After Comparison")
    compare_year = None
    new_pt: Optional[tuple[float, float]] = None
    if compare_mode:
        compare_year = st.selectbox(
            "Baseline Comparison Year",
            options=classified_years if classified_years else [2018, 2020, 2023, 2025, 2026],
            index=0,
        )
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.caption(f"Baseline Year: {compare_year} (click either map to inspect)")
            map_cmp_out = st_folium(
                _build_map(compare_year),
                height=500,
                use_container_width=True,
                key="map_cmp",
                feature_group_to_add=fg_pin,
                returned_objects=["last_clicked"],
            )
        with m_col2:
            st.caption(f"Primary Year: {sel_year} (click either map to inspect)")
            map_pri_out = st_folium(
                _build_map(sel_year),
                height=500,
                use_container_width=True,
                key="map_pri",
                feature_group_to_add=fg_pin,
                returned_objects=["last_clicked"],
            )
        cmp_click = map_cmp_out.get("last_clicked") if map_cmp_out else None
        pri_click = map_pri_out.get("last_clicked") if map_pri_out else None
        if cmp_click:
            pt_c = (cmp_click["lat"], cmp_click["lng"])
            if pt_c != st.session_state.last_cmp_clicked:
                st.session_state.last_cmp_clicked = pt_c
                new_pt = pt_c
        if pri_click:
            pt_p = (pri_click["lat"], pri_click["lng"])
            if pt_p != st.session_state.last_pri_clicked:
                st.session_state.last_pri_clicked = pt_p
                new_pt = pt_p
    else:
        map_out = st_folium(
            _build_map(sel_year),
            height=540,
            use_container_width=True,
            key="map_single",
            feature_group_to_add=fg_pin,
            returned_objects=["last_clicked"],
        )
        if map_out and map_out.get("last_clicked"):
            pt_s = (map_out["last_clicked"]["lat"], map_out["last_clicked"]["lng"])
            if pt_s != st.session_state.last_clicked:
                new_pt = pt_s

    if new_pt and new_pt != st.session_state.last_clicked:
        st.session_state.last_clicked = new_pt
        st.rerun()

    st.markdown("### 🛰️ Point Satellite Imagery & Classification Inspector")
    preset_col, lat_col, lon_col, btn_col = st.columns([3, 1.5, 1.5, 1.5])
    presets = {
        "Select sample location (optional)...": None,
        "South-West Expansion (Bahria / Raiwind Rd)": (31.368, 74.185),
        "DHA Phase 6–8 (South-East)": (31.465, 74.455),
        "Central Lahore (Gulberg / Model Town)": (31.505, 74.345),
        "Ravi Riverfront": (31.595, 74.295),
    }
    with preset_col:
        chosen_preset = st.selectbox("Quick Sample Location", list(presets.keys()), label_visibility="collapsed")
    cur_lat = st.session_state.last_clicked[0] if st.session_state.last_clicked else 31.465
    cur_lon = st.session_state.last_clicked[1] if st.session_state.last_clicked else 74.345
    with lat_col:
        manual_lat = st.number_input("Lat", value=float(round(cur_lat, 5)), format="%.5f", label_visibility="collapsed")
    with lon_col:
        manual_lon = st.number_input("Lon", value=float(round(cur_lon, 5)), format="%.5f", label_visibility="collapsed")
    with btn_col:
        if st.button("Inspect Point", use_container_width=True):
            target = (manual_lat, manual_lon)
            if target != st.session_state.last_clicked:
                st.session_state.last_clicked = target
                st.rerun()
    if chosen_preset != st.session_state.last_chosen_preset:
        st.session_state.last_chosen_preset = chosen_preset
        if presets.get(chosen_preset):
            st.session_state.last_clicked = presets[chosen_preset]
            st.rerun()
    if st.session_state.last_clicked:
        clat, clon = st.session_state.last_clicked
        with st.spinner("Fetching Sentinel-2 true-color RGB crop from backend..."):
            try:
                cmp_q = f"&compare_year={compare_year}" if compare_year else ""
                insp = cached_inspect(
                    st.session_state.backend_url,
                    f"/api/layers/inspect?study_area_id={city_id}&lat={round(clat, 5)}&lon={round(clon, 5)}&year={sel_year}{cmp_q}",
                )
                items = [x for x in [insp.get("primary"), insp.get("comparison")] if x]
                cols = st.columns(len(items))
                for col, item in zip(cols, items):
                    with col:
                        st.markdown(f"**Year {item['year']}** — `{item['lat']}, {item['lon']}`")
                        sat_info = item.get("satellite")
                        if sat_info and sat_info.get("rgb_data_url"):
                            b64 = sat_info["rgb_data_url"].split(",", 1)[1]
                            st.image(
                                base64.b64decode(b64),
                                caption=f"Sentinel-2 RGB ({item['year']}) • ~{sat_info['patch_km']}×{sat_info['patch_km']} km",
                                width=420,
                            )
                        else:
                            st.warning(item.get("satellite_error") or "Satellite RGB unavailable for this point.")
                        conf_pct = f"{item['confidence']*100:.1f}%" if item["confidence"] is not None else "—"
                        st.write(f"**Predicted Class:** {item['landcover_class']} | **Confidence:** {conf_pct}")
                        if sat_info:
                            st.write(
                                f"**NDVI:** `{sat_info.get('ndvi')}` | "
                                f"**NDBI:** `{sat_info.get('ndbi')}` | "
                                f"**MNDWI:** `{sat_info.get('mndwi')}`"
                            )
            except Exception as exc:
                st.error(f"Inspection failed: {exc}")
    else:
        st.caption("Click anywhere inside Lahore District on the map above to inspect Sentinel-2 RGB imagery & indices.")


# ================= PAGE: URBAN EXPANSION =================
elif page == "Urban Expansion":
    if latest_change:
        s = latest_change["summary"]
        st.subheader(
            f"Land-Cover Transition Matrix (km²) — {latest_change['year_t1']} (rows) → {latest_change['year_t2']} (cols)"
        )
        labels = s["class_labels"]
        tm_df = pd.DataFrame(s["transition_matrix_km2"], index=labels, columns=labels)
        st.dataframe(tm_df, use_container_width=True)

        comp_df = pd.DataFrame(
            {
                "Class": labels,
                str(latest_change["year_t1"]): [s["t1_class_areas_km2"].get(l, 0) for l in labels],
                str(latest_change["year_t2"]): [s["t2_class_areas_km2"].get(l, 0) for l in labels],
            }
        )
        fig_cmp = px.bar(
            comp_df.melt(id_vars="Class", var_name="Year", value_name="Area (km²)"),
            x="Class",
            y="Area (km²)",
            color="Year",
            barmode="group",
            template="plotly_dark",
            title="Class Area Comparison (km²)",
        )
        fig_cmp.update_layout(paper_bgcolor="#0B1222", plot_bgcolor="#0B1222")
        st.plotly_chart(fig_cmp, use_container_width=True)
    else:
        st.info("No change-detection runs available yet.")


# ================= PAGE: HISTORICAL COMPARISON =================
elif page == "Historical Comparison":
    st.subheader("Run New Change Detection on Backend")
    hc1, hc2, hc3, hc4 = st.columns([1, 1, 1, 1])
    t1_in = hc1.number_input("Baseline Year (T1)", min_value=2015, max_value=2030, value=2018)
    t2_in = hc2.number_input("Target Year (T2)", min_value=2015, max_value=2030, value=2026)
    thresh_in = hc3.slider("Confidence Threshold", 0.0, 1.0, 0.55, 0.05)
    if hc4.button("Run Change Detection", type="primary", use_container_width=True):
        with st.spinner("Running pixel-by-pixel comparison on backend..."):
            try:
                api_post(
                    "/api/change-detection/run",
                    {
                        "study_area_id": city_id,
                        "year_t1": int(t1_in),
                        "year_t2": int(t2_in),
                        "confidence_threshold": float(thresh_in),
                    },
                )
                st.success("Change detection completed!")
                st.rerun()
            except Exception as exc:
                st.error(f"Failed: {exc}")

    for c in changes:
        with st.expander(
            f"{c['year_t1']} → {c['year_t2']} | Newly Built-up: {c['newly_built_up_km2']} km² | Conf ≥ {int(c['confidence_threshold']*100)}%"
        ):
            st.json({k: v for k, v in c["summary"].items() if k != "hotspots"})


# ================= PAGE: MODEL PERFORMANCE =================
elif page == "Model Performance":
    if latest_model:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{latest_model['accuracy']*100:.2f}%", latest_model["model_name"])
        m2.metric("Macro Precision", f"{latest_model['macro_precision']*100:.2f}%")
        m3.metric("Macro Recall", f"{latest_model['macro_recall']*100:.2f}%")
        m4.metric("Macro F1", f"{latest_model['macro_f1']*100:.2f}%", f"Pretrained: {latest_model['pretrained_weights_used']}")

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            hist = latest_model.get("training_history", [])
            if hist:
                hdf = pd.DataFrame(hist)
                fig_loss = go.Figure()
                fig_loss.add_trace(go.Scatter(x=hdf["epoch"], y=hdf["train_loss"], mode="lines", name="Train Loss"))
                fig_loss.add_trace(go.Scatter(x=hdf["epoch"], y=hdf["val_loss"], mode="lines", name="Val Loss"))
                fig_loss.update_layout(
                    title="Training & Validation Loss Curve",
                    template="plotly_dark",
                    paper_bgcolor="#0B1222",
                    plot_bgcolor="#0B1222",
                )
                st.plotly_chart(fig_loss, use_container_width=True)

        with col_m2:
            cm = latest_model.get("confusion_matrix", [])
            lbls = [c["class_name"] for c in latest_model.get("per_class", [])]
            if cm and lbls:
                fig_cm = px.imshow(
                    cm,
                    x=lbls,
                    y=lbls,
                    text_auto=True,
                    color_continuous_scale="Tealgrn",
                    title="Confusion Matrix (Spatial Test Split)",
                    template="plotly_dark",
                )
                fig_cm.update_layout(paper_bgcolor="#0B1222", plot_bgcolor="#0B1222")
                st.plotly_chart(fig_cm, use_container_width=True)

        st.subheader("Class-Wise Performance")
        st.dataframe(pd.DataFrame(latest_model.get("per_class", [])), use_container_width=True)
    else:
        st.info("No evaluated ViT model recorded yet.")


# ================= PAGE: REPORTS =================
elif page == "Reports":
    reports = api_get(f"/api/reports?study_area_id={city_id}", data_ver)
    rc1, rc2, rc3 = st.columns([1, 1, 2])
    rep_t1 = rc1.number_input(
        "Report T1", min_value=2015, max_value=2030, value=latest_change["year_t1"] if latest_change else 2018
    )
    rep_t2 = rc2.number_input(
        "Report T2", min_value=2015, max_value=2030, value=latest_change["year_t2"] if latest_change else 2026
    )
    if rc3.button("Generate New PDF Report", type="primary"):
        with st.spinner("Generating PDF on backend..."):
            try:
                api_post(
                    "/api/reports/generate",
                    {"study_area_id": city_id, "year_t1": int(rep_t1), "year_t2": int(rep_t2)},
                )
                st.success("Report generated!")
                st.rerun()
            except Exception as exc:
                st.error(f"Report failed: {exc}")

    for r in reports:
        col_r1, col_r2 = st.columns([3, 1])
        col_r1.write(f"📄 **{r['study_area_id']} ({r['year_t1']}–{r['year_t2']})** • `{r['created_at']}`")
        if col_r2.button("Prepare PDF", key=f"prep_rep_{r['id']}"):
            pdf_bytes = requests.get(f"{st.session_state.backend_url}{r['download_url']}", timeout=25).content
            col_r2.download_button(
                "Download PDF",
                data=pdf_bytes,
                file_name=f"landwatch_{r['study_area_id']}_{r['year_t1']}_{r['year_t2']}.pdf",
                mime="application/pdf",
                key=f"dl_rep_{r['id']}",
            )


# ================= PAGE: BACKEND PIPELINE =================
elif page == "Backend Pipeline":
    sat_meta = api_get(f"/api/satellite/metadata?study_area_id={city_id}", data_ver)
    st.subheader("Live Colab / Backend Pipeline Controls")
    bp1, bp2 = st.columns(2)
    with bp1:
        cls_year = st.number_input("Classify Year (requires satellite .tif on backend)", min_value=2015, max_value=2030, value=2026)
        if st.button("Run ViT Classification on Backend"):
            with st.spinner(f"Running ViT inference for {int(cls_year)}..."):
                try:
                    res = api_post("/api/landcover/classify", {"study_area_id": city_id, "year": int(cls_year)}, timeout=300)
                    st.success(f"Classified {int(cls_year)}: {res}")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    with bp2:
        stac_year = st.number_input("Acquire Sentinel-2 via Open STAC (Year)", min_value=2015, max_value=2030, value=2025)
        if st.button("Acquire Sentinel-2 STAC Composite"):
            with st.spinner(f"Fetching Sentinel-2 composite for {int(stac_year)}..."):
                try:
                    res = api_post("/api/satellite/acquire-stac", {"study_area_id": city_id, "year": int(stac_year)}, timeout=300)
                    st.success(f"Acquired {int(stac_year)}!")
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    st.subheader(f"Registered Satellite Composites ({len(sat_meta)})")
    if sat_meta:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Year": s["year"],
                        "Collection": s["collection"],
                        "Scenes": s["scene_count"],
                        "Missing %": s["missing_percent"],
                        "File": s["file_path"],
                    }
                    for s in sat_meta
                ]
            ),
            use_container_width=True,
        )
    else:
        st.caption("No satellite GeoTIFFs registered in backend DB yet.")


# Non-blocking background auto-sync watcher (runs only when Auto-Sync toggle is ON)
if auto_poll:
    @st.fragment(run_every=20)
    def _watch_backend_pipeline() -> None:
        try:
            pstat = api_get(f"/api/system/pipeline-status?study_area_id={city_id}", data_version="uncached", timeout=6)
            ver = str(pstat.get("data_version"))
            if st.session_state.last_data_version and ver != st.session_state.last_data_version:
                st.session_state.last_data_version = ver
                cached_get.clear()
                cached_status.clear()
                st.rerun()
        except Exception:
            pass

    _watch_backend_pipeline()
