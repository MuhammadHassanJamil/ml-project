"""FastAPI REST API routes for LandWatch AI."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.config import get_settings
from backend.database.models import (
    ChangeDetectionResult,
    HistoricalClassification,
    LandCoverClassification,
    ModelEvaluation,
    ModelVersion,
    ProcessingJob,
    Report,
    SatelliteImage,
    StudyArea,
)
from backend.database.session import get_db
from backend.services.raster_render import (
    CHANGE_COLORS_RGBA,
    CLASS_COLORS_RGBA,
    inspect_location_at_latlon,
    render_categorical_raster_png,
)
from backend.services.report_service import generate_urban_expansion_pdf
from backend.services.sync_results import (
    _compute_class_areas_from_raster,
    auto_sync_if_changed,
    compute_outputs_fingerprint,
    sync_local_outputs,
)
from geospatial.acquisition.copernicus_pipeline import acquire_sentinel2_composite_stac
from geospatial.acquisition.gee_pipeline import GEECredentialsError, acquire_sentinel2_composite_gee
from geospatial.boundaries.boundary_manager import get_city_config
from geospatial.change_detection.detector import detect_landcover_changes
from geospatial.dataset_prep.patch_extractor import apply_human_review
from geospatial.preprocessing.raster_utils import inspect_raster_coverage
from ml.inference.predictor import classify_raster_with_vit

router = APIRouter(prefix="/api", tags=["LandWatch AI"])
settings = get_settings()


class ChangeDetectionRequest(BaseModel):
    study_area_id: str = "lahore_district"
    year_t1: int = Field(..., ge=2015, le=2035)
    year_t2: int = Field(..., ge=2015, le=2035)
    confidence_threshold: float = Field(default=0.65, ge=0.0, le=1.0)


class ClassifyRequest(BaseModel):
    study_area_id: str = "lahore_district"
    year: int
    model_version_id: Optional[int] = None


class ReportRequest(BaseModel):
    study_area_id: str = "lahore_district"
    year_t1: int
    year_t2: int


class ReviewPatchRequest(BaseModel):
    year: int
    patch_id: str
    review_status: str  # approved | corrected | excluded
    reviewed_label_id: Optional[int] = None
    reviewer_notes: str = ""


class GEEAcquireRequest(BaseModel):
    study_area_id: str = "lahore_district"
    year: int
    scale_m: int = 20
    cloud_threshold: float = 0.60


class STACAcquireRequest(BaseModel):
    study_area_id: str = "lahore_district"
    year: int
    target_resolution_m: int = 60
    max_cloud_cover: float = 20.0
    max_scenes: int = 8


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> dict[str, Any]:
    areas_count = db.query(StudyArea).count()
    sync_info = auto_sync_if_changed(db, study_area_id=settings.DEFAULT_STUDY_AREA)
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "database_backend": "postgis" if settings.is_postgis else "sqlite",
        "study_areas_loaded": areas_count,
        "data_version": sync_info.get("data_version", compute_outputs_fingerprint()),
    }


@router.post("/system/sync-outputs")
def sync_outputs_endpoint(
    study_area_id: str = "lahore_district",
    force_refresh: bool = True,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Scan local data/processed, ml/checkpoints, data/satellite, and reports into DB."""
    res = sync_local_outputs(db, study_area_id=study_area_id, force_refresh=force_refresh)
    res["data_version"] = compute_outputs_fingerprint()
    return res


@router.get("/system/pipeline-status")
def get_pipeline_status(
    study_area_id: str = "lahore_district", db: Session = Depends(get_db)
) -> dict[str, Any]:
    """Auto-sync newly created files on disk and return current live data_version & counts."""
    sync_info = auto_sync_if_changed(db, study_area_id=study_area_id)
    return {
        "study_area_id": study_area_id,
        "data_version": sync_info["data_version"],
        "auto_synced": sync_info["synced"],
        "satellite_count": db.query(SatelliteImage).filter(SatelliteImage.study_area_id == study_area_id).count(),
        "classification_count": db.query(LandCoverClassification).filter(LandCoverClassification.study_area_id == study_area_id).count(),
        "change_detection_count": db.query(ChangeDetectionResult).filter(ChangeDetectionResult.study_area_id == study_area_id).count(),
        "model_evaluation_count": db.query(ModelEvaluation).count(),
        "report_count": db.query(Report).filter(Report.study_area_id == study_area_id).count(),
    }


@router.get("/study-areas")
def list_study_areas(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    areas = db.query(StudyArea).all()
    return [
        {
            "id": a.id,
            "name": a.name,
            "province_or_state": a.province_or_state,
            "country": a.country,
            "admin_level": a.admin_level,
            "storage_crs": a.storage_crs,
            "area_crs": a.area_crs,
            "geodesic_area_km2": a.geodesic_area_km2,
            "boundary_exists": Path(a.boundary_path).exists(),
            "metadata": a.metadata_json,
        }
        for a in areas
    ]


@router.get("/study-areas/{city_id}/boundary")
def get_study_area_boundary(city_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    area = db.query(StudyArea).filter(StudyArea.id == city_id).first()
    if not area:
        raise HTTPException(status_code=404, detail=f"Study area '{city_id}' not found.")
    path = Path(area.boundary_path)
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Boundary GeoJSON missing at {path}. Run boundary import first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/satellite/years")
def get_available_years(
    study_area_id: str = "lahore_district", db: Session = Depends(get_db)
) -> dict[str, Any]:
    auto_sync_if_changed(db, study_area_id=study_area_id)
    city = get_city_config(study_area_id, settings.CITIES_CONFIG_PATH)
    target_years = city.get("target_years", [2018, 2020, 2023, 2025, 2026])
    images = (
        db.query(SatelliteImage)
        .filter(SatelliteImage.study_area_id == study_area_id)
        .order_by(SatelliteImage.year)
        .all()
    )
    classifications = (
        db.query(LandCoverClassification)
        .filter(LandCoverClassification.study_area_id == study_area_id)
        .all()
    )
    classified_years = {c.year for c in classifications}
    img_by_year = {img.year: img for img in images}

    return {
        "study_area_id": study_area_id,
        "target_years": target_years,
        "available_satellite_years": sorted(img_by_year.keys()),
        "available_classified_years": sorted(classified_years),
        "years_detail": [
            {
                "year": y,
                "has_satellite": y in img_by_year,
                "has_classification": y in classified_years,
                "is_demo": img_by_year[y].is_demo if y in img_by_year else False,
            }
            for y in sorted(set(target_years) | set(img_by_year.keys()) | classified_years)
        ],
    }


@router.get("/satellite/metadata")
def get_satellite_metadata(
    study_area_id: str = "lahore_district", db: Session = Depends(get_db)
) -> list[dict[str, Any]]:
    auto_sync_if_changed(db, study_area_id=study_area_id)
    images = (
        db.query(SatelliteImage)
        .filter(SatelliteImage.study_area_id == study_area_id)
        .order_by(SatelliteImage.year)
        .all()
    )
    return [
        {
            "id": img.id,
            "year": img.year,
            "sensor": img.sensor,
            "collection": img.collection,
            "scene_count": img.scene_count,
            "missing_percent": img.missing_percent,
            "file_path": img.file_path,
            "is_demo": img.is_demo,
            "metadata": img.metadata_json,
        }
        for img in images
    ]


@router.post("/satellite/upload")
def upload_satellite_composite(
    study_area_id: str = Form("lahore_district"),
    year: int = Form(...),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    out_dir = Path(settings.DATA_DIR) / "satellite"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = study_area_id.replace("_district", "")
    dest = out_dir / f"{prefix}_{year}.tif"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    coverage = inspect_raster_coverage(dest)
    img = SatelliteImage(
        study_area_id=study_area_id,
        year=year,
        sensor="Sentinel-2 Level-2A (Uploaded)",
        collection="USER_UPLOAD",
        scene_count=1,
        missing_percent=coverage.get("missing_percent", 0.0),
        file_path=str(dest),
        metadata_json=coverage,
        is_demo=False,
    )
    db.add(img)
    db.commit()
    db.refresh(img)
    return {"id": img.id, "year": year, "coverage": coverage}


@router.post("/satellite/acquire-gee")
def trigger_gee_acquisition(req: GEEAcquireRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        meta = acquire_sentinel2_composite_gee(
            year=req.year,
            city_id=req.study_area_id,
            output_dir=Path(settings.DATA_DIR) / "satellite",
            scale_m=req.scale_m,
            cloud_threshold=req.cloud_threshold,
            config_path=settings.CITIES_CONFIG_PATH,
        )
    except GEECredentialsError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"GEE acquisition failed: {exc}")

    img = SatelliteImage(
        study_area_id=req.study_area_id,
        year=req.year,
        sensor=meta["sensor"],
        collection=meta["collection"],
        scene_count=meta["scene_count"],
        missing_percent=meta.get("coverage", {}).get("missing_percent", 0.0),
        file_path=meta["output_file"],
        metadata_json=meta,
        is_demo=False,
    )
    db.add(img)
    db.commit()
    db.refresh(img)
    return {"id": img.id, "metadata": meta}


@router.post("/satellite/acquire-stac")
def trigger_stac_acquisition(req: STACAcquireRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Acquire Sentinel-2 L2A composite via open Element84 Earth Search STAC COGs."""
    try:
        meta = acquire_sentinel2_composite_stac(
            year=req.year,
            city_id=req.study_area_id,
            output_dir=Path(settings.DATA_DIR) / "satellite",
            target_resolution_m=req.target_resolution_m,
            max_cloud_cover=req.max_cloud_cover,
            max_scenes=req.max_scenes,
            config_path=settings.CITIES_CONFIG_PATH,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Open STAC acquisition failed: {exc}")

    img = SatelliteImage(
        study_area_id=req.study_area_id,
        year=req.year,
        sensor=meta["sensor"],
        collection=meta["collection"],
        scene_count=meta["scene_count"],
        missing_percent=meta.get("coverage", {}).get("missing_percent", 0.0),
        file_path=meta["output_file"],
        metadata_json=meta,
        is_demo=False,
    )
    db.add(img)
    db.commit()
    db.refresh(img)
    return {"id": img.id, "metadata": meta}


@router.get("/landcover/stats")
def get_landcover_stats(
    study_area_id: str = "lahore_district",
    year: Optional[int] = None,
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    auto_sync_if_changed(db, study_area_id=study_area_id)
    q = db.query(LandCoverClassification).filter(
        LandCoverClassification.study_area_id == study_area_id
    )
    if year is not None:
        q = q.filter(LandCoverClassification.year == year)
    rows = q.order_by(LandCoverClassification.year).all()
    return [
        {
            "id": r.id,
            "study_area_id": r.study_area_id,
            "year": r.year,
            "model_version_id": r.model_version_id,
            "class_areas_km2": r.class_areas_km2_json,
            "config": r.config_json,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@router.post("/landcover/classify")
def run_classification(req: ClassifyRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    sat = (
        db.query(SatelliteImage)
        .filter(SatelliteImage.study_area_id == req.study_area_id, SatelliteImage.year == req.year)
        .order_by(SatelliteImage.id.desc())
        .first()
    )
    if not sat or not Path(sat.file_path).exists():
        raise HTTPException(
            status_code=404,
            detail=f"No satellite composite found for {req.study_area_id} year {req.year}.",
        )

    mv = (
        db.query(ModelVersion).filter(ModelVersion.id == req.model_version_id).first()
        if req.model_version_id
        else db.query(ModelVersion).order_by(ModelVersion.id.desc()).first()
    )
    if not mv or not Path(mv.checkpoint_path).exists():
        raise HTTPException(
            status_code=404,
            detail="No trained ViT model checkpoint found. Train a model from scratch first.",
        )

    out_dir = Path(settings.DATA_DIR) / "processed"
    cls_tif = out_dir / f"{req.study_area_id}_{req.year}_landcover.tif"
    cnf_tif = out_dir / f"{req.study_area_id}_{req.year}_confidence.tif"

    tile_sz = int((mv.vit_config_json or {}).get("image_size", 16))
    res = classify_raster_with_vit(
        raster_path=sat.file_path,
        model_dir=mv.checkpoint_path,
        output_class_tif=cls_tif,
        output_conf_tif=cnf_tif,
        tile_size=tile_sz,
        stride=max(1, tile_sz // 2),
        batch_size=128,
        use_tta=True,
    )
    (out_dir / f"{req.study_area_id}_{req.year}_landcover.png").unlink(missing_ok=True)
    areas = _compute_class_areas_from_raster(cls_tif)

    lc = LandCoverClassification(
        study_area_id=req.study_area_id,
        year=req.year,
        satellite_image_id=sat.id,
        model_version_id=mv.id,
        class_areas_km2_json=areas,
        class_raster_path=str(cls_tif),
        confidence_raster_path=str(cnf_tif),
        config_json={"mean_confidence": res["mean_confidence"], "tile_size": tile_sz},
    )
    db.add(lc)
    db.commit()
    db.refresh(lc)
    db.add(
        HistoricalClassification(
            classification_id=lc.id,
            study_area_id=req.study_area_id,
            year=req.year,
            summary_json=res,
        )
    )
    db.commit()
    return {"classification_id": lc.id, **res}


@router.get("/change-detection")
def get_change_detection_results(
    study_area_id: str = "lahore_district",
    year_t1: Optional[int] = None,
    year_t2: Optional[int] = None,
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    auto_sync_if_changed(db, study_area_id=study_area_id)
    q = db.query(ChangeDetectionResult).filter(
        ChangeDetectionResult.study_area_id == study_area_id
    )
    if year_t1 is not None:
        q = q.filter(ChangeDetectionResult.year_t1 == year_t1)
    if year_t2 is not None:
        q = q.filter(ChangeDetectionResult.year_t2 == year_t2)
    rows = q.order_by(ChangeDetectionResult.id.desc()).all()
    return [
        {
            "id": r.id,
            "study_area_id": r.study_area_id,
            "year_t1": r.year_t1,
            "year_t2": r.year_t2,
            "confidence_threshold": r.confidence_threshold,
            "newly_built_up_km2": r.newly_built_up_km2,
            "urban_growth_percentage": r.urban_growth_percentage,
            "summary": r.summary_json,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@router.post("/change-detection/run")
def run_change_detection_endpoint(
    req: ChangeDetectionRequest, db: Session = Depends(get_db)
) -> dict[str, Any]:
    if req.year_t1 >= req.year_t2:
        raise HTTPException(status_code=400, detail="year_t1 must be earlier than year_t2.")

    c1 = (
        db.query(LandCoverClassification)
        .filter(
            LandCoverClassification.study_area_id == req.study_area_id,
            LandCoverClassification.year == req.year_t1,
        )
        .order_by(LandCoverClassification.id.desc())
        .first()
    )
    c2 = (
        db.query(LandCoverClassification)
        .filter(
            LandCoverClassification.study_area_id == req.study_area_id,
            LandCoverClassification.year == req.year_t2,
        )
        .order_by(LandCoverClassification.id.desc())
        .first()
    )
    if not c1 or not c2:
        raise HTTPException(
            status_code=404,
            detail=f"Classifications required for both {req.year_t1} and {req.year_t2}.",
        )

    out_change_tif = (
        Path(settings.DATA_DIR)
        / "processed"
        / f"{req.study_area_id}_change_{req.year_t1}_{req.year_t2}.tif"
    )
    summary = detect_landcover_changes(
        t1_class_raster=c1.class_raster_path,
        t2_class_raster=c2.class_raster_path,
        year_t1=req.year_t1,
        year_t2=req.year_t2,
        t1_conf_raster=c1.confidence_raster_path,
        t2_conf_raster=c2.confidence_raster_path,
        confidence_threshold=req.confidence_threshold,
        output_change_raster=out_change_tif,
    )

    rec = ChangeDetectionResult(
        study_area_id=req.study_area_id,
        year_t1=req.year_t1,
        year_t2=req.year_t2,
        t1_classification_id=c1.id,
        t2_classification_id=c2.id,
        confidence_threshold=req.confidence_threshold,
        newly_built_up_km2=summary["newly_built_up_km2"],
        urban_growth_percentage=summary["urban_growth_percentage"],
        summary_json=summary,
        change_raster_path=str(out_change_tif),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return {"id": rec.id, "summary": summary}


@router.get("/layers/landcover/{year}")
def get_landcover_layer_overlay(
    year: int, study_area_id: str = "lahore_district", db: Session = Depends(get_db)
) -> dict[str, Any]:
    auto_sync_if_changed(db, study_area_id=study_area_id)
    lc = (
        db.query(LandCoverClassification)
        .filter(
            LandCoverClassification.study_area_id == study_area_id,
            LandCoverClassification.year == year,
        )
        .order_by(LandCoverClassification.id.desc())
        .first()
    )
    if not lc or not Path(lc.class_raster_path).exists():
        raise HTTPException(status_code=404, detail=f"No land-cover raster for {year}.")

    png_path = Path(settings.DATA_DIR) / "processed" / f"{study_area_id}_{year}_landcover.png"
    info = render_categorical_raster_png(lc.class_raster_path, png_path, CLASS_COLORS_RGBA)
    return {
        "image_url": f"/api/layers/file/{png_path.name}",
        "bounds": info["bounds_leaflet"],
        "year": year,
    }


@router.get("/layers/change/{year_t1}/{year_t2}")
def get_change_layer_overlay(
    year_t1: int,
    year_t2: int,
    study_area_id: str = "lahore_district",
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    auto_sync_if_changed(db, study_area_id=study_area_id)
    cd = (
        db.query(ChangeDetectionResult)
        .filter(
            ChangeDetectionResult.study_area_id == study_area_id,
            ChangeDetectionResult.year_t1 == year_t1,
            ChangeDetectionResult.year_t2 == year_t2,
        )
        .order_by(ChangeDetectionResult.id.desc())
        .first()
    )
    if not cd or not cd.change_raster_path or not Path(cd.change_raster_path).exists():
        raise HTTPException(status_code=404, detail=f"No change raster for {year_t1}-{year_t2}.")

    png_path = Path(settings.DATA_DIR) / "processed" / f"{study_area_id}_change_{year_t1}_{year_t2}.png"
    info = render_categorical_raster_png(cd.change_raster_path, png_path, CHANGE_COLORS_RGBA)
    return {
        "image_url": f"/api/layers/file/{png_path.name}",
        "bounds": info["bounds_leaflet"],
        "year_t1": year_t1,
        "year_t2": year_t2,
    }


@router.get("/layers/file/{filename}")
def serve_layer_png(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = Path(settings.DATA_DIR) / "processed" / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="Layer image not found.")
    return FileResponse(target, media_type="image/png")


@router.get("/layers/inspect")
def inspect_map_point(
    lat: float,
    lon: float,
    year: int,
    compare_year: Optional[int] = None,
    study_area_id: str = "lahore_district",
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Inspect land-cover class, confidence, and Sentinel-2 RGB image crop at (lat, lon)."""
    def _resolve_year(yr: int) -> dict[str, Any]:
        lc = (
            db.query(LandCoverClassification)
            .filter(
                LandCoverClassification.study_area_id == study_area_id,
                LandCoverClassification.year == yr,
            )
            .order_by(LandCoverClassification.id.desc())
            .first()
        )
        sat = (
            db.query(SatelliteImage)
            .filter(
                SatelliteImage.study_area_id == study_area_id,
                SatelliteImage.year == yr,
            )
            .order_by(SatelliteImage.id.desc())
            .first()
        )
        prefix = study_area_id.replace("_district", "")
        local_tif = Path(settings.DATA_DIR) / "satellite" / f"{prefix}_{yr}.tif"
        sat_source: Optional[str] = None
        if sat and Path(sat.file_path).exists():
            sat_source = sat.file_path
        elif local_tif.exists():
            sat_source = str(local_tif)
        elif study_area_id == "lahore_district" and yr in (2018, 2020, 2023, 2025, 2026):
            sat_source = f"https://huggingface.co/datasets/MHASSAN178/landwatch-lahore-s2/resolve/main/satellite/lahore_{yr}.tif"

        return inspect_location_at_latlon(
            lat=lat,
            lon=lon,
            year=yr,
            class_raster_path=lc.class_raster_path if lc else None,
            conf_raster_path=lc.confidence_raster_path if lc else None,
            sat_source=sat_source,
            confidence_threshold=settings.CHANGE_CONFIDENCE_THRESHOLD,
        )

    primary = _resolve_year(year)
    comparison = _resolve_year(compare_year) if compare_year is not None else None
    return {"primary": primary, "comparison": comparison}


@router.get("/models/performance")
def get_model_performance(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    auto_sync_if_changed(db, study_area_id=settings.DEFAULT_STUDY_AREA)
    evals = db.query(ModelEvaluation).order_by(ModelEvaluation.id.desc()).all()
    results = []
    for ev in evals:
        mv = ev.model_version
        results.append(
            {
                "evaluation_id": ev.id,
                "model_name": mv.name if mv else "Unknown",
                "architecture": mv.architecture if mv else "ViTForImageClassification",
                "pretrained_weights_used": mv.pretrained_weights_used if mv else False,
                "vit_config": mv.vit_config_json if mv else {},
                "dataset_name": ev.dataset_name,
                "accuracy": ev.accuracy,
                "macro_precision": ev.macro_precision,
                "macro_recall": ev.macro_recall,
                "macro_f1": ev.macro_f1,
                "confusion_matrix": ev.confusion_matrix_json,
                "per_class": ev.per_class_json,
                "training_history": ev.training_history_json,
                "created_at": ev.created_at.isoformat(),
            }
        )
    return results


@router.post("/reports/generate")
def generate_report_endpoint(req: ReportRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    area = db.query(StudyArea).filter(StudyArea.id == req.study_area_id).first()
    area_name = area.name if area else req.study_area_id

    sats = (
        db.query(SatelliteImage)
        .filter(
            SatelliteImage.study_area_id == req.study_area_id,
            SatelliteImage.year.in_([req.year_t1, req.year_t2]),
        )
        .all()
    )
    sat_list = [
        {
            "year": s.year,
            "collection": s.collection,
            "sensor": s.sensor,
            "scene_count": s.scene_count,
            "missing_percent": s.missing_percent,
        }
        for s in sats
    ]

    cd = (
        db.query(ChangeDetectionResult)
        .filter(
            ChangeDetectionResult.study_area_id == req.study_area_id,
            ChangeDetectionResult.year_t1 == req.year_t1,
            ChangeDetectionResult.year_t2 == req.year_t2,
        )
        .order_by(ChangeDetectionResult.id.desc())
        .first()
    )
    ev = db.query(ModelEvaluation).order_by(ModelEvaluation.id.desc()).first()
    ev_dict = (
        {
            "dataset_name": ev.dataset_name,
            "accuracy": ev.accuracy,
            "macro_precision": ev.macro_precision,
            "macro_recall": ev.macro_recall,
            "macro_f1": ev.macro_f1,
        }
        if ev
        else None
    )

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    pdf_path = Path(settings.REPORTS_DIR) / f"landwatch_{req.study_area_id}_{req.year_t1}_{req.year_t2}_{ts}.pdf"
    generate_urban_expansion_pdf(
        output_path=pdf_path,
        study_area_name=area_name,
        year_t1=req.year_t1,
        year_t2=req.year_t2,
        satellite_sources=sat_list,
        change_summary=cd.summary_json if cd else None,
        model_eval=ev_dict,
    )

    rep = Report(
        study_area_id=req.study_area_id,
        year_t1=req.year_t1,
        year_t2=req.year_t2,
        file_path=str(pdf_path),
        format="pdf",
        metadata_json={"has_change_summary": cd is not None, "has_model_eval": ev is not None},
    )
    db.add(rep)
    db.commit()
    db.refresh(rep)
    return {
        "id": rep.id,
        "file_path": rep.file_path,
        "download_url": f"/api/reports/{rep.id}/download",
    }


@router.get("/reports")
def list_reports(
    study_area_id: str = "lahore_district", db: Session = Depends(get_db)
) -> list[dict[str, Any]]:
    auto_sync_if_changed(db, study_area_id=study_area_id)
    rows = (
        db.query(Report)
        .filter(Report.study_area_id == study_area_id)
        .order_by(Report.id.desc())
        .all()
    )
    return [
        {
            "id": r.id,
            "study_area_id": r.study_area_id,
            "year_t1": r.year_t1,
            "year_t2": r.year_t2,
            "format": r.format,
            "download_url": f"/api/reports/{r.id}/download",
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


@router.get("/reports/{report_id}/download")
def download_report(report_id: int, db: Session = Depends(get_db)) -> FileResponse:
    rep = db.query(Report).filter(Report.id == report_id).first()
    if not rep or not Path(rep.file_path).exists():
        raise HTTPException(status_code=404, detail="Report file not found.")
    return FileResponse(
        rep.file_path,
        media_type="application/pdf",
        filename=Path(rep.file_path).name,
    )


@router.get("/labeling/manifest/{year}")
def get_labeling_manifest(year: int) -> dict[str, Any]:
    manifest_path = Path(settings.DATA_DIR) / "training" / f"review_manifest_{year}.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail=f"No labeling manifest for {year}.")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@router.post("/labeling/review")
def submit_patch_review(req: ReviewPatchRequest) -> dict[str, Any]:
    manifest_path = Path(settings.DATA_DIR) / "training" / f"review_manifest_{req.year}.json"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail=f"No labeling manifest for {req.year}.")
    try:
        updated = apply_human_review(
            manifest_path=manifest_path,
            patch_id=req.patch_id,
            review_status=req.review_status,
            reviewed_label_id=req.reviewed_label_id,
            reviewer_notes=req.reviewer_notes,
        )
        return updated
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
