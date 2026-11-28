"""Comprehensive automated test suite for LandWatch AI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from shapely.geometry import Polygon
import geopandas as gpd

from geospatial.boundaries.boundary_manager import validate_boundary_gdf
from geospatial.change_detection.detector import detect_landcover_changes
from geospatial.dataset_prep.patch_extractor import apply_human_review, extract_patches_for_labeling
from geospatial.indices.spectral_indices import compute_all_indices
from geospatial.preprocessing.raster_utils import (
    align_raster_to_reference,
    clip_raster_to_boundary,
    inspect_raster_coverage,
)
from ml.evaluation.metrics import compute_classification_metrics
from ml.inference.predictor import classify_raster_with_vit
from ml.models.vit_landcover import LandCoverViTSettings, build_vit_from_scratch
from ml.training.dataset import SentinelPatchDataset, load_spatial_splits_from_manifest
from ml.training.train import TrainingConfig, train_vit_from_scratch


def _write_synthetic_class_raster(
    path: Path,
    arr: np.ndarray,
    crs: str = "EPSG:32643",
    pixel_size_m: float = 100.0,
    nodata: int = 255,
) -> None:
    transform = from_origin(430000.0, 3500000.0, pixel_size_m, pixel_size_m)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(arr.astype(np.uint8), 1)


def _write_synthetic_conf_raster(
    path: Path,
    arr: np.ndarray,
    crs: str = "EPSG:32643",
    pixel_size_m: float = 100.0,
) -> None:
    transform = from_origin(430000.0, 3500000.0, pixel_size_m, pixel_size_m)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=0.0,
    ) as dst:
        dst.write(arr.astype(np.float32), 1)


def test_lahore_boundary_if_present() -> None:
    gj = Path("data/boundaries/lahore_district.geojson")
    if not gj.exists():
        pytest.skip("lahore_district.geojson not downloaded yet")
    gdf = gpd.read_file(gj)
    _, val = validate_boundary_gdf(
        gdf, area_crs="EPSG:32643", expected_min_km2=1200.0, expected_max_km2=2500.0
    )
    assert val.is_valid
    assert val.crs == "EPSG:4326"
    assert 1400.0 <= val.geodesic_area_km2 <= 2200.0


def test_spectral_indices_and_nodata() -> None:
    b3 = np.array([[0.2, 0.3], [0.1, 0.0]], dtype=np.float32)
    b4 = np.array([[0.1, 0.2], [0.1, 0.0]], dtype=np.float32)
    b8 = np.array([[0.5, 0.2], [0.1, 0.0]], dtype=np.float32)
    b11 = np.array([[0.1, 0.4], [0.1, 0.0]], dtype=np.float32)
    nodata_mask = np.array([[False, False], [False, True]])

    idx = compute_all_indices({"B3": b3, "B4": b4, "B8": b8, "B11": b11}, nodata_mask=nodata_mask)
    assert np.isclose(idx["NDVI"][0, 0], (0.5 - 0.1) / (0.5 + 0.1), atol=1e-4)
    assert np.isclose(idx["NDBI"][0, 1], (0.4 - 0.2) / (0.4 + 0.2), atol=1e-4)
    assert np.isnan(idx["NDVI"][1, 1])


def test_vit_from_scratch_forward_pass() -> None:
    import torch

    settings = LandCoverViTSettings(image_size=64, patch_size=8, num_channels=6)
    model = build_vit_from_scratch(settings)
    x = torch.randn(2, 6, 64, 64)
    out = model(pixel_values=x)
    assert out.logits.shape == (2, 5)


def test_metrics_computation() -> None:
    y_true = [0, 1, 2, 3, 4, 0, 1]
    y_pred = [0, 1, 2, 3, 4, 1, 1]
    m = compute_classification_metrics(y_true, y_pred)
    assert 0.0 <= m["accuracy"] <= 1.0
    assert len(m["confusion_matrix"]) == 5
    assert len(m["per_class"]) == 5


def test_synthetic_change_detection_exact_area_and_uncertainty(tmp_path: Path) -> None:
    # 10x10 grid at 100m x 100m => each pixel = 0.01 km2; total = 1.00 km2
    t1 = np.full((10, 10), 1, dtype=np.uint8)  # All Agricultural land (1)
    t1[:2, :] = 0  # Top 20 pixels = Built-up (0.20 km2)

    t2 = t1.copy()
    t2[2:4, :] = 0  # Next 20 pixels converted Agriculture -> Built-up (0.20 km2)
    t2[9, 0] = 0    # 1 pixel with low confidence -> should be excluded as Uncertain

    conf1 = np.full((10, 10), 0.90, dtype=np.float32)
    conf2 = np.full((10, 10), 0.90, dtype=np.float32)
    conf2[9, 0] = 0.40  # Below 0.65 threshold

    p_t1 = tmp_path / "t1.tif"
    p_t2 = tmp_path / "t2.tif"
    p_c1 = tmp_path / "c1.tif"
    p_c2 = tmp_path / "c2.tif"
    p_chg = tmp_path / "change.tif"

    _write_synthetic_class_raster(p_t1, t1)
    _write_synthetic_class_raster(p_t2, t2)
    _write_synthetic_conf_raster(p_c1, conf1)
    _write_synthetic_conf_raster(p_c2, conf2)

    res = detect_landcover_changes(
        t1_class_raster=p_t1,
        t2_class_raster=p_t2,
        year_t1=2018,
        year_t2=2025,
        t1_conf_raster=p_c1,
        t2_conf_raster=p_c2,
        confidence_threshold=0.65,
        output_change_raster=p_chg,
    )
    assert np.isclose(res["existing_built_up_km2"], 0.20, atol=1e-4)
    assert np.isclose(res["newly_built_up_km2"], 0.20, atol=1e-4)
    assert np.isclose(res["uncertain_area_km2"], 0.01, atol=1e-4)
    assert np.isclose(res["urban_growth_percentage"], 100.0, atol=1e-2)
    assert p_chg.exists()


def test_clip_raster_to_boundary(tmp_path: Path) -> None:
    arr = np.ones((1, 10, 10), dtype=np.float32)
    src_tif = tmp_path / "src.tif"
    transform = from_origin(430000.0, 3500000.0, 100.0, 100.0)
    with rasterio.open(
        src_tif,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="float32",
        crs="EPSG:32643",
        transform=transform,
    ) as dst:
        dst.write(arr)

    poly = Polygon([(430200, 3499800), (430600, 3499800), (430600, 3499400), (430200, 3499400)])
    gj_path = tmp_path / "poly.geojson"
    gpd.GeoDataFrame({"id": [1]}, geometry=[poly], crs="EPSG:32643").to_file(gj_path, driver="GeoJSON")

    clipped = tmp_path / "clipped.tif"
    stats = clip_raster_to_boundary(src_tif, gj_path, clipped)
    assert clipped.exists()
    assert stats["valid_pixels"] > 0
    cov = inspect_raster_coverage(clipped)
    assert cov["crs"] == "EPSG:32643"


def test_fastapi_endpoints() -> None:
    from backend.app.main import app

    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        r_areas = client.get("/api/study-areas")
        assert r_areas.status_code == 200
        assert any(a["id"] == "lahore_district" for a in r_areas.json())

        r_years = client.get("/api/satellite/years?study_area_id=lahore_district")
        assert r_years.status_code == 200
        assert 2018 in r_years.json()["target_years"]

        r_rep = client.post(
            "/api/reports/generate",
            json={"study_area_id": "lahore_district", "year_t1": 2018, "year_t2": 2025},
        )
        assert r_rep.status_code == 200
        dl_url = r_rep.json()["download_url"]
        r_dl = client.get(dl_url)
        assert r_dl.status_code == 200
        assert r_dl.headers["content-type"] == "application/pdf"

        r_sync = client.post("/api/system/sync-outputs?study_area_id=lahore_district")
        assert r_sync.status_code == 200
        assert "classifications_synced" in r_sync.json()

        r_insp = client.get("/api/layers/inspect?lat=31.5204&lon=74.3587&year=2025&study_area_id=lahore_district")
        assert r_insp.status_code == 200
        assert r_insp.json()["primary"]["year"] == 2025

        r_pipe = client.get("/api/system/pipeline-status?study_area_id=lahore_district")
        assert r_pipe.status_code == 200
        assert "data_version" in r_pipe.json()


def test_patch_extraction_vit_training_and_inference_e2e(tmp_path: Path) -> None:
    """Test Stage 3-5 end-to-end: patch extraction, human review, ViT from scratch, inference."""
    # Create a 128x128 6-band synthetic Sentinel-2 raster with distinct spectral classes
    arr = np.zeros((6, 128, 128), dtype=np.float32)
    # Top-left 64x64: vegetation-like (high NIR B8=0.6, low Red B4=0.1)
    arr[1, :64, :64] = 0.15  # B3
    arr[2, :64, :64] = 0.10  # B4
    arr[3, :64, :64] = 0.60  # B8
    arr[4, :64, :64] = 0.12  # B11
    # Top-right 64x64: built-up-like (high SWIR B11=0.45, lower NIR B8=0.20)
    arr[1, :64, 64:] = 0.18
    arr[2, :64, 64:] = 0.22
    arr[3, :64, 64:] = 0.20
    arr[4, :64, 64:] = 0.45
    # Bottom-left 64x64: water-like (MNDWI > 0.15: B3=0.35, B11=0.05)
    arr[1, 64:, :64] = 0.35
    arr[2, 64:, :64] = 0.10
    arr[3, 64:, :64] = 0.08
    arr[4, 64:, :64] = 0.05
    # Bottom-right 64x64: bare-like
    arr[1, 64:, 64:] = 0.25
    arr[2, 64:, 64:] = 0.28
    arr[3, 64:, 64:] = 0.30
    arr[4, 64:, 64:] = 0.29

    sat_tif = tmp_path / "syn_s2.tif"
    transform = from_origin(430000.0, 3500000.0, 20.0, 20.0)
    with rasterio.open(
        sat_tif,
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=6,
        dtype="float32",
        crs="EPSG:32643",
        transform=transform,
        nodata=-9999.0,
    ) as dst:
        dst.write(arr)

    prep = extract_patches_for_labeling(
        raster_path=sat_tif,
        year=2025,
        output_dir=tmp_path / "train_data",
        patch_size=64,
        stride=64,
    )
    assert prep["total_patches"] == 4
    manifest_path = Path(prep["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    first_id = manifest["patches"][0]["patch_id"]
    updated = apply_human_review(manifest_path, first_id, "approved", reviewer_notes="Verified")
    assert updated["review_status"] == "approved"

    splits = load_spatial_splits_from_manifest(manifest_path, require_human_review=False)
    all_samples = splits["train"] + splits["val"] + splits["test"]
    assert len(all_samples) >= 3

    ds = SentinelPatchDataset(all_samples, augment=True, expected_channels=9)
    assert ds[0][0].shape == (9, 64, 64)
    v_cfg = LandCoverViTSettings(
        image_size=64, patch_size=16, num_channels=9, hidden_size=48, num_hidden_layers=2, num_attention_heads=2, intermediate_size=96
    )
    t_cfg = TrainingConfig(
        epochs=2, batch_size=2, warmup_epochs=1, patience=2, use_amp=False, output_dir=str(tmp_path / "ckpt")
    )
    summary = train_vit_from_scratch(ds, ds, ds, vit_settings=v_cfg, train_cfg=t_cfg)
    assert summary["pretrained_weights_used"] is False
    assert (tmp_path / "ckpt" / "best_model").exists()

    inf_res = classify_raster_with_vit(
        raster_path=sat_tif,
        model_dir=tmp_path / "ckpt" / "best_model",
        output_class_tif=tmp_path / "pred_cls.tif",
        output_conf_tif=tmp_path / "pred_conf.tif",
        tile_size=64,
        stride=32,
        use_tta=True,
    )
    assert inf_res["tiles_classified"] >= 4
    assert Path(inf_res["class_raster"]).exists()


def test_raster_alignment(tmp_path: Path) -> None:
    ref_tif = tmp_path / "ref.tif"
    src_tif = tmp_path / "src.tif"
    aligned_tif = tmp_path / "aligned.tif"
    _write_synthetic_class_raster(ref_tif, np.zeros((10, 10), dtype=np.uint8), pixel_size_m=100.0)
    _write_synthetic_class_raster(src_tif, np.ones((20, 20), dtype=np.uint8), pixel_size_m=50.0)
    info = align_raster_to_reference(src_tif, ref_tif, aligned_tif)
    assert info["width"] == 10 and info["height"] == 10

