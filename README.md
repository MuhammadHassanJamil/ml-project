# LandWatch AI — Urban Expansion Monitoring Platform

LandWatch AI is an end-to-end geospatial AI platform for monitoring urban expansion, agricultural land conversion, vegetation loss, and water-body changes using **Sentinel-2 Level-2A Surface Reflectance** imagery and a **Vision Transformer (ViT) trained from scratch**.

Initial geographical pilot: **Lahore District, Punjab, Pakistan** (configurable for any city via `config/cities.yaml`).

---

## Architecture

- **`geospatial/`**: Boundary validation (`EPSG:4326` + `EPSG:32643` UTM 43N), Google Earth Engine (`COPERNICUS/S2_SR_HARMONIZED` + `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`) & Copernicus Data Space STAC pipelines, raster clipping/alignment, spectral indices (`NDVI`, `NDBI`, `MNDWI`), patch extraction with human-in-the-loop review, and pixel-by-pixel change detection with confidence thresholding.
- **`ml/`**: `ViTForImageClassification` instantiated from `ViTConfig` with randomly initialized weights (never pretrained), spatial-block train/val/test splitting (no spatial leakage), AdamW + CosineAnnealingLR + early stopping, evaluation metrics, and tiled GeoTIFF inference.
- **`backend/`**: FastAPI REST API + SQLAlchemy ORM (PostgreSQL/PostGIS in Docker, SQLite dev fallback) + ReportLab PDF report generation.
- **`frontend/`**: React + TypeScript + Tailwind + Leaflet interactive map explorer + Recharts analytics dashboard.

---

## Quick Start (Local Development)

### 1. Python Environment & Boundary Acquisition
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env

# Download and validate Lahore District (ADM2) boundary from geoBoundaries
python -m geospatial.boundaries.boundary_manager
```

### 2. Run Backend API
```powershell
uvicorn backend.app.main:app --reload --port 8000
```
Open API docs at `http://127.0.0.1:8000/docs`.

### 3. Run Frontend Dashboard
```powershell
cd frontend
npm install
npm run dev
```
Open dashboard at `http://localhost:5173`.

### 4. Run Automated Tests
```powershell
pytest -v
```

---

## Deploying Frontend to Streamlit Cloud + Backend on Google Colab

1. **Start the Colab Backend Server:**
   - Open `notebooks/03_colab_backend_server.ipynb` in Google Colab (with **T4 GPU**).
   - Run all cells; Cell 4 starts FastAPI + Cloudflare Tunnel and prints a public URL like `https://xxxx.trycloudflare.com`.
2. **Deploy the Streamlit Frontend (`share.streamlit.io`):**
   - Select repository `MuhammadHassanJamil/ml-project`, branch `main`, and main file path **`streamlit_app/app.py`** (uses lightweight `streamlit_app/requirements.txt`).
   - Optionally set `BACKEND_URL = "https://xxxx.trycloudflare.com"` in Streamlit App Secrets, or paste the Colab URL directly in the Streamlit sidebar.
   - Whenever the backend generates new classifications, change-detection runs, or PDF reports, the backend auto-syncs (`GET /api/system/pipeline-status`) and Streamlit refreshes automatically.

---

## Acquiring Real Sentinel-2 Imagery

1. **Google Earth Engine (Recommended)**:
   - Run `earthengine authenticate` and set `GEE_PROJECT_ID` (or `GEE_SERVICE_ACCOUNT` + `GEE_PRIVATE_KEY_FILE`) in `.env`.
   - Trigger acquisition for each target year (2018, 2020, 2023, 2025, 2026) via `POST /api/satellite/acquire-gee` or `geospatial.acquisition.gee_pipeline.acquire_sentinel2_composite_gee`.
2. **Copernicus Data Space Ecosystem (Alternative)**:
   - Register at dataspace.copernicus.eu and set `CDSE_CLIENT_ID` and `CDSE_CLIENT_SECRET` in `.env`.

---

## Adding Another City

Add a new entry under `cities:` in `config/cities.yaml` with its `boundary_path`, `area_crs` (appropriate UTM zone), and `seasonal_window`, then restart the backend.

---

## Scientific Limitations & Data Integrity

- **Spectral Resolution**: Sentinel-2 bands `B11` and `B12` have native 20m resolution; resampling to 10m does not add true 10m spatial detail.
- **Weak Labels**: Heuristic spectral indices or Dynamic World / ESA WorldCover references are weak candidate labels and require human review before being treated as ground truth.
- **Uncertainty**: Pixels with classification confidence below `CHANGE_CONFIDENCE_THRESHOLD` (default `0.65`) are placed in an explicit `Uncertain` category and excluded from confirmed urban expansion totals.
- **Legal Status**: Satellite-derived land-cover transitions do not indicate legal authorization or zoning compliance.
