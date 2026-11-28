"""FastAPI application entrypoint for LandWatch AI."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes import router
from backend.app.config import get_settings
from backend.database.models import StudyArea
from backend.database.session import SessionLocal, init_db
from backend.services.sync_results import sync_local_outputs
from geospatial.boundaries.boundary_manager import load_cities_config

logger = logging.getLogger(__name__)
settings = get_settings()


def _seed_study_areas_from_config() -> None:
    """Sync cities from config/cities.yaml into the database."""
    cfg_path = Path(settings.CITIES_CONFIG_PATH)
    if not cfg_path.exists():
        return
    cfg = load_cities_config(cfg_path)
    db = SessionLocal()
    try:
        for city_id, city in cfg.get("cities", {}).items():
            meta_json = {}
            area_km2 = 0.0
            meta_path = Path(city.get("metadata_path", ""))
            if meta_path.exists():
                meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
                area_km2 = float(meta_json.get("validation", {}).get("geodesic_area_km2", 0.0))

            existing = db.query(StudyArea).filter(StudyArea.id == city_id).first()
            if existing is None:
                db.add(
                    StudyArea(
                        id=city_id,
                        name=city.get("name", city_id),
                        province_or_state=city.get("province_or_state", ""),
                        country=city.get("country", ""),
                        admin_level=city.get("admin_level", "ADM2"),
                        storage_crs=city.get("storage_crs", "EPSG:4326"),
                        area_crs=city.get("area_crs", "EPSG:32643"),
                        geodesic_area_km2=area_km2,
                        boundary_path=city.get("boundary_path", ""),
                        metadata_json=meta_json,
                    )
                )
            else:
                if area_km2 > 0:
                    existing.geodesic_area_km2 = area_km2
                if meta_json:
                    existing.metadata_json = meta_json
        db.commit()
        for city_id in cfg.get("cities", {}).keys():
            sync_local_outputs(db, study_area_id=city_id)
    finally:
        db.close()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    _seed_study_areas_from_config()
    yield


app = FastAPI(
    title="LandWatch AI API",
    description="Geospatial AI & Urban Expansion Monitoring Platform (Sentinel-2 + ViT from scratch)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
