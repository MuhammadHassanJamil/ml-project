"""Sync real Colab/local pipeline outputs on disk into the LandWatch AI database.

Never fabricates metrics or rasters: only reads files that actually exist under
`data/satellite/`, `ml/checkpoints/`, `data/processed/`, and `reports/`.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from sqlalchemy.orm import Session

from backend.app.config import get_settings
from backend.database.models import (
    ChangeDetectionResult,
    HistoricalClassification,
    LandCoverClassification,
    ModelEvaluation,
    ModelVersion,
    Report,
    SatelliteImage,
)
from backend.database.session import SessionLocal, init_db
from geospatial.change_detection.detector import _compute_pixel_area_km2, detect_landcover_changes
from geospatial.preprocessing.raster_utils import inspect_raster_coverage
from ml.models.vit_landcover import ID2LABEL

settings = get_settings()
_LAST_FINGERPRINT_BY_AREA: dict[str, str] = {}


def compute_outputs_fingerprint() -> str:
    """Compute a fast deterministic hash of pipeline output files on disk."""
    entries: list[str] = []
    patterns = [
        (Path(settings.DATA_DIR) / "satellite", "*.tif"),
        (Path(settings.DATA_DIR) / "processed", "*.tif"),
        (Path(settings.CHECKPOINTS_DIR), "*/training_summary.json"),
        (Path(settings.REPORTS_DIR), "*.pdf"),
    ]
    for root, pat in patterns:
        if not root.exists():
            continue
        for p in sorted(root.glob(pat)):
            try:
                st = p.stat()
                entries.append(f"{p.as_posix()}:{st.st_size}:{int(st.st_mtime)}")
            except OSError:
                continue
    raw = "|".join(entries).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def auto_sync_if_changed(
    db: Session,
    study_area_id: str = "lahore_district",
) -> dict[str, Any]:
    """Automatically sync newly created/updated files on disk into the database."""
    fp = compute_outputs_fingerprint()
    prev = _LAST_FINGERPRINT_BY_AREA.get(study_area_id)
    if prev == fp:
        return {"synced": False, "data_version": fp}
    res = sync_local_outputs(db, study_area_id=study_area_id, force_refresh=(prev is not None))
    _LAST_FINGERPRINT_BY_AREA[study_area_id] = fp
    return {"synced": True, "data_version": fp, **res}


def _compute_class_areas_from_raster(class_tif: Path) -> dict[str, float]:
    with rasterio.open(class_tif) as src:
        arr = src.read(1)
        px_km2 = _compute_pixel_area_km2(src)
        return {
            ID2LABEL[k]: round(float(np.sum(arr == k) * px_km2), 4)
            for k in range(5)
        }


def sync_local_outputs(
    db: Session,
    study_area_id: str = "lahore_district",
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Scan local directories for real pipeline artifacts and register them in SQLite/PostGIS."""
    summary: dict[str, Any] = {
        "satellite_synced": [],
        "models_synced": [],
        "classifications_synced": [],
        "change_detections_synced": [],
        "reports_synced": [],
    }
    proc_dir = Path(settings.DATA_DIR) / "processed"
    if force_refresh:
        for old_png in proc_dir.glob(f"{study_area_id}_*.png"):
            old_png.unlink(missing_ok=True)

    # 1. Sync Satellite Composites
    sat_dir = Path(settings.DATA_DIR) / "satellite"
    prefix = study_area_id.replace("_district", "")
    for tif in sorted(sat_dir.glob(f"{prefix}_*.tif")):
        m = re.search(r"_(\d{4})\.tif$", tif.name)
        if not m:
            continue
        yr = int(m.group(1))
        existing = (
            db.query(SatelliteImage)
            .filter(SatelliteImage.study_area_id == study_area_id, SatelliteImage.year == yr)
            .first()
        )
        if existing is None:
            meta_file = tif.with_suffix(".metadata.json")
            meta_json = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
            cov = meta_json.get("coverage") or inspect_raster_coverage(tif)
            db.add(
                SatelliteImage(
                    study_area_id=study_area_id,
                    year=yr,
                    sensor=meta_json.get("sensor", "Sentinel-2 Level-2A"),
                    collection=meta_json.get("collection", "COPERNICUS/S2_SR_HARMONIZED"),
                    scene_count=int(meta_json.get("scene_count", 0)),
                    missing_percent=float(cov.get("missing_percent", 0.0)),
                    file_path=str(tif),
                    metadata_json=meta_json or cov,
                    is_demo=False,
                )
            )
            summary["satellite_synced"].append(yr)
    db.commit()

    # 2. Sync Trained ViT Checkpoints & Evaluations
    ckpt_root = Path(settings.CHECKPOINTS_DIR)
    latest_mv: ModelVersion | None = db.query(ModelVersion).order_by(ModelVersion.id.desc()).first()
    for ts_file in sorted(ckpt_root.glob("*/training_summary.json")):
        run_dir = ts_file.parent
        model_name = run_dir.name
        best_dir = run_dir / "best_model"
        ts_data = json.loads(ts_file.read_text(encoding="utf-8"))

        mv = db.query(ModelVersion).filter(ModelVersion.name == model_name).first()
        if mv is None:
            mv = ModelVersion(
                name=model_name,
                architecture=ts_data.get("model_architecture", "ViTForImageClassification"),
                pretrained_weights_used=bool(ts_data.get("pretrained_weights_used", False)),
                vit_config_json=ts_data.get("vit_settings", {}),
                checkpoint_path=str(best_dir if best_dir.exists() else run_dir),
            )
            db.add(mv)
            db.commit()
            db.refresh(mv)
            summary["models_synced"].append(model_name)
        elif force_refresh:
            mv.architecture = ts_data.get("model_architecture", "ViTForImageClassification")
            mv.vit_config_json = ts_data.get("vit_settings", {})
            mv.checkpoint_path = str(best_dir if best_dir.exists() else run_dir)
            db.commit()
            summary["models_synced"].append(model_name)
        latest_mv = mv

        test_metrics = ts_data.get("test_metrics")
        if test_metrics:
            ev = (
                db.query(ModelEvaluation)
                .filter(ModelEvaluation.model_version_id == mv.id)
                .first()
            )
            if ev is None:
                db.add(
                    ModelEvaluation(
                        model_version_id=mv.id,
                        dataset_name=f"{study_area_id}_spatial_test",
                        accuracy=float(test_metrics.get("accuracy", 0.0)),
                        macro_precision=float(test_metrics.get("macro_precision", 0.0)),
                        macro_recall=float(test_metrics.get("macro_recall", 0.0)),
                        macro_f1=float(test_metrics.get("macro_f1", 0.0)),
                        confusion_matrix_json=test_metrics.get("confusion_matrix", []),
                        per_class_json=test_metrics.get("per_class", []),
                        training_history_json=ts_data.get("history", []),
                    )
                )
                db.commit()
            elif force_refresh:
                ev.accuracy = float(test_metrics.get("accuracy", 0.0))
                ev.macro_precision = float(test_metrics.get("macro_precision", 0.0))
                ev.macro_recall = float(test_metrics.get("macro_recall", 0.0))
                ev.macro_f1 = float(test_metrics.get("macro_f1", 0.0))
                ev.confusion_matrix_json = test_metrics.get("confusion_matrix", [])
                ev.per_class_json = test_metrics.get("per_class", [])
                ev.training_history_json = ts_data.get("history", [])
                db.commit()

    # 3. Sync Land-Cover Classification Rasters
    cls_by_year: dict[int, LandCoverClassification] = {}
    for cls_tif in sorted(proc_dir.glob(f"{study_area_id}_*_landcover.tif")):
        m = re.search(r"_(\d{4})_landcover\.tif$", cls_tif.name)
        if not m:
            continue
        yr = int(m.group(1))
        conf_tif = proc_dir / f"{study_area_id}_{yr}_confidence.tif"
        existing = (
            db.query(LandCoverClassification)
            .filter(
                LandCoverClassification.study_area_id == study_area_id,
                LandCoverClassification.year == yr,
            )
            .first()
        )
        if existing is None or force_refresh:
            areas = _compute_class_areas_from_raster(cls_tif)
            if existing is None:
                lc = LandCoverClassification(
                    study_area_id=study_area_id,
                    year=yr,
                    model_version_id=latest_mv.id if latest_mv else None,
                    class_areas_km2_json=areas,
                    class_raster_path=str(cls_tif),
                    confidence_raster_path=str(conf_tif) if conf_tif.exists() else None,
                    config_json={"source": "synced_from_disk"},
                )
                db.add(lc)
                db.commit()
                db.refresh(lc)
            else:
                lc = existing
                lc.model_version_id = latest_mv.id if latest_mv else None
                lc.class_areas_km2_json = areas
                lc.class_raster_path = str(cls_tif)
                lc.confidence_raster_path = str(conf_tif) if conf_tif.exists() else None
                db.commit()
            db.add(
                HistoricalClassification(
                    classification_id=lc.id,
                    study_area_id=study_area_id,
                    year=yr,
                    summary_json={"class_areas_km2": areas},
                )
            )
            db.commit()
            cls_by_year[yr] = lc
            summary["classifications_synced"].append(yr)
        else:
            cls_by_year[yr] = existing

    # 4. Sync or Compute Change Detection for earliest -> latest classified years
    years_sorted = sorted(cls_by_year.keys())
    if len(years_sorted) >= 2:
        t1, t2 = years_sorted[0], years_sorted[-1]
        existing_cd = (
            db.query(ChangeDetectionResult)
            .filter(
                ChangeDetectionResult.study_area_id == study_area_id,
                ChangeDetectionResult.year_t1 == t1,
                ChangeDetectionResult.year_t2 == t2,
            )
            .first()
        )
        if existing_cd is None or force_refresh:
            c1, c2 = cls_by_year[t1], cls_by_year[t2]
            out_chg = proc_dir / f"{study_area_id}_change_{t1}_{t2}.tif"
            cd_summary = detect_landcover_changes(
                t1_class_raster=c1.class_raster_path,
                t2_class_raster=c2.class_raster_path,
                year_t1=t1,
                year_t2=t2,
                t1_conf_raster=c1.confidence_raster_path,
                t2_conf_raster=c2.confidence_raster_path,
                confidence_threshold=settings.CHANGE_CONFIDENCE_THRESHOLD,
                output_change_raster=out_chg,
            )
            if existing_cd is None:
                db.add(
                    ChangeDetectionResult(
                        study_area_id=study_area_id,
                        year_t1=t1,
                        year_t2=t2,
                        t1_classification_id=c1.id,
                        t2_classification_id=c2.id,
                        confidence_threshold=settings.CHANGE_CONFIDENCE_THRESHOLD,
                        newly_built_up_km2=cd_summary["newly_built_up_km2"],
                        urban_growth_percentage=cd_summary["urban_growth_percentage"],
                        summary_json=cd_summary,
                        change_raster_path=str(out_chg),
                    )
                )
            else:
                existing_cd.t1_classification_id = c1.id
                existing_cd.t2_classification_id = c2.id
                existing_cd.newly_built_up_km2 = cd_summary["newly_built_up_km2"]
                existing_cd.urban_growth_percentage = cd_summary["urban_growth_percentage"]
                existing_cd.summary_json = cd_summary
                existing_cd.change_raster_path = str(out_chg)
            db.commit()
            summary["change_detections_synced"].append(f"{t1}->{t2}")

    # 5. Sync PDF Reports
    rep_dir = Path(settings.REPORTS_DIR)
    for pdf in sorted(rep_dir.glob("*.pdf")):
        existing_rep = db.query(Report).filter(Report.file_path == str(pdf)).first()
        if existing_rep is None:
            nums = re.findall(r"(\d{4})", pdf.name)
            t1 = int(nums[0]) if len(nums) >= 2 else 2018
            t2 = int(nums[1]) if len(nums) >= 2 else 2026
            db.add(
                Report(
                    study_area_id=study_area_id,
                    year_t1=t1,
                    year_t2=t2,
                    file_path=str(pdf),
                    format="pdf",
                    metadata_json={"source": "synced_from_disk"},
                )
            )
            db.commit()
            summary["reports_synced"].append(pdf.name)

    return summary


if __name__ == "__main__":
    init_db()
    db = SessionLocal()
    try:
        res = sync_local_outputs(db)
        print(json.dumps(res, indent=2))
    finally:
        db.close()
