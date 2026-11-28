"""ORM models for LandWatch AI with full data provenance."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class StudyArea(Base):
    __tablename__ = "study_areas"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    province_or_state: Mapped[str] = mapped_column(String(128), default="")
    country: Mapped[str] = mapped_column(String(128), default="")
    admin_level: Mapped[str] = mapped_column(String(16), default="ADM2")
    storage_crs: Mapped[str] = mapped_column(String(32), default="EPSG:4326")
    area_crs: Mapped[str] = mapped_column(String(32), default="EPSG:32643")
    geodesic_area_km2: Mapped[float] = mapped_column(Float, default=0.0)
    boundary_path: Mapped[str] = mapped_column(String(512), nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class SatelliteImage(Base):
    __tablename__ = "satellite_images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    study_area_id: Mapped[str] = mapped_column(ForeignKey("study_areas.id"), nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    sensor: Mapped[str] = mapped_column(String(128), default="Sentinel-2 L2A")
    collection: Mapped[str] = mapped_column(String(128), default="COPERNICUS/S2_SR_HARMONIZED")
    scene_count: Mapped[int] = mapped_column(Integer, default=0)
    missing_percent: Mapped[float] = mapped_column(Float, default=0.0)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending")
    study_area_id: Mapped[str] = mapped_column(String(64), default="lahore_district")
    parameters_json: Mapped[dict] = mapped_column(JSON, default=dict)
    result_json: Mapped[dict] = mapped_column(JSON, default=dict)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    architecture: Mapped[str] = mapped_column(String(128), default="ViTForImageClassification")
    pretrained_weights_used: Mapped[bool] = mapped_column(Boolean, default=False)
    vit_config_json: Mapped[dict] = mapped_column(JSON, default=dict)
    checkpoint_path: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    evaluations: Mapped[list["ModelEvaluation"]] = relationship(back_populates="model_version")


class ModelEvaluation(Base):
    __tablename__ = "model_evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"), nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(128), nullable=False)
    accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    macro_precision: Mapped[float] = mapped_column(Float, nullable=False)
    macro_recall: Mapped[float] = mapped_column(Float, nullable=False)
    macro_f1: Mapped[float] = mapped_column(Float, nullable=False)
    confusion_matrix_json: Mapped[list] = mapped_column(JSON, default=list)
    per_class_json: Mapped[list] = mapped_column(JSON, default=list)
    training_history_json: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    model_version: Mapped["ModelVersion"] = relationship(back_populates="evaluations")


class LandCoverClassification(Base):
    __tablename__ = "land_cover_classifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    study_area_id: Mapped[str] = mapped_column(ForeignKey("study_areas.id"), nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    satellite_image_id: Mapped[Optional[int]] = mapped_column(ForeignKey("satellite_images.id"), nullable=True)
    model_version_id: Mapped[Optional[int]] = mapped_column(ForeignKey("model_versions.id"), nullable=True)
    class_areas_km2_json: Mapped[dict] = mapped_column(JSON, default=dict)
    class_raster_path: Mapped[str] = mapped_column(String(512), nullable=False)
    confidence_raster_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    config_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class HistoricalClassification(Base):
    __tablename__ = "historical_classifications"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    classification_id: Mapped[int] = mapped_column(ForeignKey("land_cover_classifications.id"), nullable=False)
    study_area_id: Mapped[str] = mapped_column(String(64), nullable=False)
    year: Mapped[int] = mapped_column(Integer, nullable=False)
    summary_json: Mapped[dict] = mapped_column(JSON, default=dict)
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ChangeDetectionResult(Base):
    __tablename__ = "change_detection_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    study_area_id: Mapped[str] = mapped_column(ForeignKey("study_areas.id"), nullable=False)
    year_t1: Mapped[int] = mapped_column(Integer, nullable=False)
    year_t2: Mapped[int] = mapped_column(Integer, nullable=False)
    t1_classification_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("land_cover_classifications.id"), nullable=True
    )
    t2_classification_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("land_cover_classifications.id"), nullable=True
    )
    confidence_threshold: Mapped[float] = mapped_column(Float, default=0.65)
    newly_built_up_km2: Mapped[float] = mapped_column(Float, default=0.0)
    urban_growth_percentage: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    summary_json: Mapped[dict] = mapped_column(JSON, default=dict)
    change_raster_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    study_area_id: Mapped[str] = mapped_column(ForeignKey("study_areas.id"), nullable=False)
    year_t1: Mapped[int] = mapped_column(Integer, nullable=False)
    year_t2: Mapped[int] = mapped_column(Integer, nullable=False)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    format: Mapped[str] = mapped_column(String(16), default="pdf")
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    email: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="analyst")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
